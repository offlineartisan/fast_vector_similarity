> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

Users calling `CosineIndex::scores`, `CosineIndex::scores_many`, or `SimilarityIndex::scores` / `scores_many` for cosine and Pearson corpora see 3.2x to 4.8x faster single-thread scoring and 2.5x to 5.4x faster 4-thread scoring on x86-64 AVX2 CPUs in default release builds, with bit-for-bit identical scores.

## What users get

`PreparedCosine::score_prepared` runs a scalar Neumaier compensated sum (`CompensatedSum::add`) one row at a time, which has a ~12-cycle loop-carried dependency per element. Batching 4 contiguous rows into one AVX2 `__m256d` loop with a 4x4 register transpose runs all 4 independent Neumaier chains in parallel with no FMA contraction, preserving exact per-row rounding and tie order.

Measured on an AMD Ryzen 9 7900X3D (x86-64 Linux) with default `cargo build --no-default-features --release` (no `-C target-cpu=native`):

| Workload | Threads | Before | After | Change |
|---|---:|---:|---:|---:|
| `CosineIndex::scores` (`1000 x 64`) | 1 (CPU 0) | 86.5 us | 26.8 us | **3.23x** |
| `CosineIndex::scores` (`1000 x 256`) | 1 (CPU 0) | 306.9 us | 76.6 us | **4.01x** |
| `CosineIndex::scores` (`1000 x 768`) | 1 (CPU 0) | 884.1 us | 213.3 us | **4.14x** |
| `CosineIndex::scores` (`4000 x 256`) | 1 (CPU 0) | 1200.0 us | 284.8 us | **4.21x** |
| `Pearson scores_many` (`32 x 1000 x 256`) | 1 (CPU 0) | 9.58 ms | 2.00 ms | **4.79x** |
| `CosineIndex::scores` (`1000 x 256`) | 4 (Rayon) | 99.2 us | 22.1 us | **4.49x** |
| `CosineIndex::scores` (`1000 x 768`) | 4 (Rayon) | 287.2 us | 53.2 us | **5.40x** |
| `Pearson scores_many` (`32 x 1000 x 256`) | 4 (Rayon) | 2.22 ms | 0.48 ms | **4.63x** |

Callers on non-AVX2 CPUs, noncontiguous/strided ndarray views, or other metrics (Spearman, Kendall, Hoeffding, distance correlation, histograms) fall back to the existing scalar path and see no change.

Cost: +138 lines in `src/cosine.rs` (plus unit test), +8 lines in `src/search.rs`, +56/-5 lines in `src/index.rs`, zero new dependencies, and no heap allocation changes.

## What changed

- `src/cosine.rs`: add `PreparedCosine::score_prepared_rows` with runtime `is_x86_feature_detected!("avx2")` dispatch to a 4-row 4x4-transposed AVX2 Neumaier kernel (`score_prepared_rows_avx2`) and scalar fallback for non-AVX2 targets, tail rows, and non-finite/non-positive norms. Add unit test `cosine::tests::score_prepared_rows_matches_scalar_bit_for_bit`.
- `src/search.rs`: add `QueryScorer::prepared_cosine` returning the prepared cosine/Pearson query.
- `src/index.rs`: dispatch contiguous prepared cosine and Pearson corpora in `SimilarityIndex::scores` and `SimilarityIndex::score_query_rows` (`scores_many`, `scores_index`) through `score_prepared_cosine_rows`.

## Testing

> **Parity scope:** "bit-exact", "0 ULP", "0 LSB" and similar wording here means our tests found no differences on x86-64 Linux (AMD Ryzen 9 7900X3D), with default `rustc --release`. We have not tested other architectures.

- `cargo test --no-default-features --release --lib --test cosine --test cosine_index --test small_query_batches --test array_layout --test shared_preparation`: all 80 tests pass, including bit-for-bit `to_bits()` checks on cancellation (`[1e16, 1.0, -1e16]`), subnormals, NaN/zero norms, and odd dimensions/row counts (run).
- Planted-bug check: swapping the `lo` operand order in `neumaier_step_avx2` causes `cosine::tests::score_prepared_rows_matches_scalar_bit_for_bit` to fail immediately (run).
- Non-x86 / ARM64 / PyO3 Python extension build: not tested.

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

We proved our separate standalone Rattle baseline (`fvs_base::score_rows_base`) and 4-row `f64x4` AVX2 Neumaier (`fvs_opt::score_rows_opt`) kernels equivalent at 0 ULP (exact canonical IEEE-754 binary64 output for every row `k < n`) with 0 axioms via `bazel test //base:fvs_base_test //opt:fvs_opt_test`. The separate `rattle-opt` branch is local only and not published here.
