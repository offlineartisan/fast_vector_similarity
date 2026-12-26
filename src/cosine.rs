//! Scale-safe cosine similarity and reusable query preparation for batch search.

use ndarray::{ArrayView1, ArrayViewMut1};
use std::borrow::Cow;

#[derive(Default)]
pub(crate) struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    pub(crate) fn add(&mut self, value: f64) {
        // Neumaier summation retains small contributions even when a later
        // opposite-sign product cancels a much larger running sum.
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    pub(crate) fn total(&self) -> f64 {
        self.sum + self.correction
    }
}

/// Cosine of the angle between two finite, nonzero vectors, in [-1, 1].
///
/// Each vector is independently scaled by its largest absolute component before
/// products are formed. This avoids overflow for finite extremes and preserves
/// vectors whose components are all subnormal. Signed products are accumulated
/// with compensation to limit cancellation. Returns NaN for an empty vector,
/// a zero vector, or any non-finite component. Lengths must be equal.
pub fn cosine_similarity(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "Input vectors must have equal lengths");
    let (Some(x_scale), Some(y_scale)) = (
        finite_scale(x.iter().copied()),
        finite_scale(y.iter().copied()),
    ) else {
        return f64::NAN;
    };
    let mut products = CompensatedSum::default();
    let mut x_squares = CompensatedSum::default();
    let mut y_squares = CompensatedSum::default();
    for (&x, &y) in x.iter().zip(y) {
        let x = x / x_scale;
        let y = y / y_scale;
        products.add(x * y);
        x_squares.add(x * x);
        y_squares.add(y * y);
    }
    (products.total() / x_squares.total().sqrt() / y_squares.total().sqrt()).clamp(-1.0, 1.0)
}

/// Pearson's product-moment correlation of paired observations in [-1, 1].
/// Returns NaN for fewer than two observations, constant vectors, or any
/// non-finite value. Unequal lengths panic. Each vector is translated and
/// scaled before centering, retaining variation near large common offsets.
pub fn pearson_correlation(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "Input vectors must have equal lengths");
    PreparedCosine::centered(ArrayView1::from(x))
        .map_or(f64::NAN, |query| query.score_centered(ArrayView1::from(y)))
}

struct Centering {
    range: crate::FiniteRange,
    mean: f64,
}

impl Centering {
    fn new(values: ArrayView1<'_, f64>) -> Option<Self> {
        if values.len() < 2 || values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let range = crate::FiniteRange::new(&values);
        if range.width == 0.0 {
            return None;
        }
        let mut sum = CompensatedSum::default();
        for &value in &values {
            sum.add(range.position(value));
        }
        Some(Self { range, mean: sum.total() / values.len() as f64 })
    }

    fn center(&self, value: f64) -> f64 {
        self.range.position(value) - self.mean
    }
}

/// Replace a row with centered, range-scaled coordinates for Pearson scoring.
/// Undefined rows keep their original coordinates and a NaN norm.
pub(crate) fn prepare_centered_in_place(mut values: ArrayViewMut1<'_, f64>) -> f64 {
    let Some(centering) = Centering::new(values.view()) else {
        return f64::NAN;
    };
    let mut squares = CompensatedSum::default();
    for value in &mut values {
        *value = centering.center(*value);
        squares.add(*value * *value);
    }
    squares.total().sqrt()
}

/// Prepare a query once, sharing its scaled coordinates and norm across rows.
/// A candidate is scanned directly in logical order without allocating a copy.
pub(crate) struct PreparedCosine<'a> {
    coordinates: Cow<'a, [f64]>,
    norm: f64,
}

impl<'a> PreparedCosine<'a> {
    pub(crate) fn new(values: impl IntoIterator<Item = f64>) -> Option<Self> {
        let mut coordinates: Vec<f64> = values.into_iter().collect();
        let norm = prepare_in_place(ArrayViewMut1::from(&mut coordinates[..]));
        if !norm.is_finite() {
            return None;
        }
        Some(Self { coordinates: Cow::Owned(coordinates), norm })
    }

    pub(crate) fn centered(values: ArrayView1<'_, f64>) -> Option<Self> {
        let mut coordinates: Vec<_> = values.iter().copied().collect();
        let norm = prepare_centered_in_place(ArrayViewMut1::from(&mut coordinates[..]));
        norm.is_finite().then_some(Self { coordinates: Cow::Owned(coordinates), norm })
    }

    /// Borrow a row already normalized or centered by an index. Noncontiguous
    /// rows need only one logical-order copy; no arithmetic is repeated.
    pub(crate) fn from_prepared(values: ArrayView1<'a, f64>, norm: f64) -> Option<Self> {
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        let coordinates = values.to_slice().map_or_else(
            || Cow::Owned(values.iter().copied().collect()),
            Cow::Borrowed,
        );
        Some(Self { coordinates, norm })
    }

    /// Retain prepared coordinates after their source index is released.
    /// Already owned coordinates move without copying or normalization.
    pub(crate) fn into_owned(self) -> PreparedCosine<'static> {
        PreparedCosine {
            coordinates: Cow::Owned(self.coordinates.into_owned()),
            norm: self.norm,
        }
    }

    /// Borrow the exact prepared coordinates for angular bucket probing.
    pub(crate) fn coordinates(&self) -> ArrayView1<'_, f64> {
        ArrayView1::from(self.coordinates.as_ref())
    }

    pub(crate) fn score_centered(&self, values: ArrayView1<'_, f64>) -> f64 {
        let Some(centering) = Centering::new(values) else {
            return f64::NAN;
        };
        self.score_transformed(values.iter().map(|&value| centering.center(value)))
    }

    pub(crate) fn score<I>(&self, values: I) -> f64
    where
        I: Iterator<Item = f64> + Clone + ExactSizeIterator,
    {
        assert_eq!(self.coordinates.len(), values.len());
        let Some(scale) = finite_scale(values.clone()) else {
            return f64::NAN;
        };
        self.score_transformed(values.map(|value| value / scale))
    }

    fn score_transformed(&self, values: impl Iterator<Item = f64>) -> f64 {
        let mut products = CompensatedSum::default();
        let mut squares = CompensatedSum::default();
        for (&query, candidate) in self.coordinates.iter().zip(values) {
            products.add(query * candidate);
            squares.add(candidate * candidate);
        }
        (products.total() / self.norm / squares.total().sqrt()).clamp(-1.0, 1.0)
    }

    /// Score coordinates already scaled by `prepare_in_place`. Keep the same
    /// product and division order as `score`, so preparing a corpus does not
    /// change exact score ties or the last bits of a result.
    pub(crate) fn score_prepared<I>(&self, values: I, norm: f64) -> f64
    where
        I: Iterator<Item = f64> + ExactSizeIterator,
    {
        assert_eq!(self.coordinates.len(), values.len());
        if !norm.is_finite() || norm <= 0.0 {
            return f64::NAN;
        }
        let mut products = CompensatedSum::default();
        for (&query, candidate) in self.coordinates.iter().zip(values) {
            products.add(query * candidate);
        }
        (products.total() / self.norm / norm).clamp(-1.0, 1.0)
    }

    /// Score a contiguous row-major slice of prepared candidate rows against this
    /// prepared query, preserving the exact per-row Neumaier accumulation and
    /// division order of [`Self::score_prepared`].
    pub(crate) fn score_prepared_rows(&self, flat: &[f64], norms: &[f64], out: &mut [f64]) {
        let d = self.coordinates.len();
        let n = out.len();
        assert_eq!(norms.len(), n);
        assert_eq!(n.checked_mul(d), Some(flat.len()));
        #[cfg(target_arch = "x86_64")]
        if d > 0 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above; slice lengths checked by assertions.
            unsafe {
                score_prepared_rows_avx2(&self.coordinates, self.norm, flat, norms, out);
            }
            return;
        }
        score_prepared_rows_scalar(&self.coordinates, self.norm, flat, norms, out);
    }
}

fn score_prepared_rows_scalar(q: &[f64], q_norm: f64, flat: &[f64], norms: &[f64], out: &mut [f64]) {
    let d = q.len();
    for (r, slot) in out.iter_mut().enumerate() {
        let norm = norms[r];
        if !norm.is_finite() || norm <= 0.0 {
            *slot = f64::NAN;
            continue;
        }
        let row = &flat[r * d..(r + 1) * d];
        let mut products = CompensatedSum::default();
        for (&query, &candidate) in q.iter().zip(row.iter()) {
            products.add(query * candidate);
        }
        *slot = (products.total() / q_norm / norm).clamp(-1.0, 1.0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn neumaier_step_avx2(
    sum: &mut std::arch::x86_64::__m256d,
    corr: &mut std::arch::x86_64::__m256d,
    val: std::arch::x86_64::__m256d,
    sign_mask: std::arch::x86_64::__m256d,
) {
    use std::arch::x86_64::*;
    let next = _mm256_add_pd(*sum, val);
    let abs_sum = _mm256_andnot_pd(sign_mask, *sum);
    let abs_val = _mm256_andnot_pd(sign_mask, val);
    // Ordered >= matches Rust's `sum.abs() >= val.abs()` including NaN fallback to `else`.
    let mask = _mm256_cmp_pd::<_CMP_GE_OQ>(abs_sum, abs_val);
    let hi = _mm256_blendv_pd(val, *sum, mask);
    let lo = _mm256_blendv_pd(*sum, val, mask);
    let err = _mm256_add_pd(_mm256_sub_pd(hi, next), lo);
    *corr = _mm256_add_pd(*corr, err);
    *sum = next;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn score_prepared_rows_avx2(
    q: &[f64],
    q_norm: f64,
    flat: &[f64],
    norms: &[f64],
    out: &mut [f64],
) {
    use std::arch::x86_64::*;
    let d = q.len();
    let n = out.len();
    let sign_mask = _mm256_set1_pd(-0.0);
    let qp = q.as_ptr();
    let mut r = 0usize;
    while r + 4 <= n {
        let n0 = *norms.get_unchecked(r);
        let n1 = *norms.get_unchecked(r + 1);
        let n2 = *norms.get_unchecked(r + 2);
        let n3 = *norms.get_unchecked(r + 3);
        if n0.is_finite() && n0 > 0.0
            && n1.is_finite() && n1 > 0.0
            && n2.is_finite() && n2 > 0.0
            && n3.is_finite() && n3 > 0.0
        {
            let p0 = flat.as_ptr().add(r * d);
            let p1 = flat.as_ptr().add((r + 1) * d);
            let p2 = flat.as_ptr().add((r + 2) * d);
            let p3 = flat.as_ptr().add((r + 3) * d);
            let mut sum = _mm256_setzero_pd();
            let mut corr = _mm256_setzero_pd();
            let mut j = 0usize;
            while j + 4 <= d {
                let qv = _mm256_loadu_pd(qp.add(j));
                let a0 = _mm256_mul_pd(qv, _mm256_loadu_pd(p0.add(j)));
                let a1 = _mm256_mul_pd(qv, _mm256_loadu_pd(p1.add(j)));
                let a2 = _mm256_mul_pd(qv, _mm256_loadu_pd(p2.add(j)));
                let a3 = _mm256_mul_pd(qv, _mm256_loadu_pd(p3.add(j)));
                // 4x4 transpose so col_k holds [row0[j+k], row1[j+k], row2[j+k], row3[j+k]].
                let t0 = _mm256_unpacklo_pd(a0, a1);
                let t1 = _mm256_unpackhi_pd(a0, a1);
                let t2 = _mm256_unpacklo_pd(a2, a3);
                let t3 = _mm256_unpackhi_pd(a2, a3);
                let c0 = _mm256_permute2f128_pd::<0x20>(t0, t2);
                let c1 = _mm256_permute2f128_pd::<0x20>(t1, t3);
                let c2 = _mm256_permute2f128_pd::<0x31>(t0, t2);
                let c3 = _mm256_permute2f128_pd::<0x31>(t1, t3);
                neumaier_step_avx2(&mut sum, &mut corr, c0, sign_mask);
                neumaier_step_avx2(&mut sum, &mut corr, c1, sign_mask);
                neumaier_step_avx2(&mut sum, &mut corr, c2, sign_mask);
                neumaier_step_avx2(&mut sum, &mut corr, c3, sign_mask);
                j += 4;
            }
            while j < d {
                let qj = _mm256_set1_pd(*qp.add(j));
                let rv = _mm256_set_pd(*p3.add(j), *p2.add(j), *p1.add(j), *p0.add(j));
                neumaier_step_avx2(&mut sum, &mut corr, _mm256_mul_pd(qj, rv), sign_mask);
                j += 1;
            }
            let mut totals = [0.0f64; 4];
            _mm256_storeu_pd(totals.as_mut_ptr(), _mm256_add_pd(sum, corr));
            *out.get_unchecked_mut(r) = (totals[0] / q_norm / n0).clamp(-1.0, 1.0);
            *out.get_unchecked_mut(r + 1) = (totals[1] / q_norm / n1).clamp(-1.0, 1.0);
            *out.get_unchecked_mut(r + 2) = (totals[2] / q_norm / n2).clamp(-1.0, 1.0);
            *out.get_unchecked_mut(r + 3) = (totals[3] / q_norm / n3).clamp(-1.0, 1.0);
        } else {
            score_prepared_rows_scalar(
                q,
                q_norm,
                &flat[r * d..(r + 4) * d],
                &norms[r..r + 4],
                &mut out[r..r + 4],
            );
        }
        r += 4;
    }
    if r < n {
        score_prepared_rows_scalar(q, q_norm, &flat[r * d..n * d], &norms[r..n], &mut out[r..n]);
    }
}

/// Scale a logical row in place and return its compensated norm. Invalid,
/// empty, and zero rows retain their coordinates and get a NaN norm, allowing
/// an index to preserve row positions without a second copy of the corpus.
pub(crate) fn prepare_in_place(mut values: ArrayViewMut1<'_, f64>) -> f64 {
    let Some(scale) = finite_scale(values.iter().copied()) else {
        return f64::NAN;
    };
    let mut squares = CompensatedSum::default();
    for value in values.iter_mut() {
        *value /= scale;
        squares.add(*value * *value);
    }
    squares.total().sqrt()
}

fn finite_scale(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut scale = 0.0_f64;
    for value in values {
        if !value.is_finite() {
            return None;
        }
        scale = scale.max(value.abs());
    }
    (scale > 0.0).then_some(scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn score_prepared_rows_matches_scalar_bit_for_bit() {
        for dim in [0, 1, 3, 4, 5, 7, 16, 37] {
            for rows in [0, 1, 3, 4, 5, 11] {
                let mut candidates = Array2::from_shape_fn((rows, dim), |(r, c)| {
                    if r == 2 && dim >= 3 && c < 3 {
                        [1.0, 1.0, 1.0][c]
                    } else if r == 4 {
                        0.0
                    } else if r == 6 && c == 0 {
                        f64::NAN
                    } else {
                        ((c * (r + 3) + r * r + 5) % 29) as f64 - 14.0
                    }
                });
                let norms: Vec<f64> = candidates
                    .rows_mut()
                    .into_iter()
                    .map(prepare_in_place)
                    .collect();
                let query_vals: Vec<f64> = (0..dim)
                    .map(|c| {
                        if dim >= 3 && c < 3 {
                            [1e16, 1.0, -1e16][c]
                        } else {
                            ((c * 11 + 3) % 17) as f64 - 8.0
                        }
                    })
                    .collect();
                let Some(prepared) = PreparedCosine::new(query_vals) else {
                    continue;
                };
                let flat = candidates.as_slice().unwrap();
                let mut actual = vec![0.0; rows];
                prepared.score_prepared_rows(flat, &norms, &mut actual);
                for r in 0..rows {
                    let expected = prepared.score_prepared(candidates.row(r).iter().copied(), norms[r]);
                    if expected.is_nan() {
                        assert!(actual[r].is_nan(), "dim={dim} rows={rows} r={r}");
                    } else {
                        assert_eq!(actual[r].to_bits(), expected.to_bits(), "dim={dim} rows={rows} r={r}");
                    }
                }
            }
        }
    }
}
