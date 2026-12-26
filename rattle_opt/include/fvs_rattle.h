#ifndef FVS_RATTLE_H
#define FVS_RATTLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Verified Rattle C ABI for fast_vector_similarity Neumaier compensated dot products:
 *   out[r] = neumaier_sum_{j=0}^{d-1} (q[j] * flat[r * d + j]) for r in 0..n.
 * Preconditions:
 *   out_len >= n, q_len >= d, flat_len >= n * d.
 * Both `base` and `opt` (`f64x4` 4-row AVX2) prove 0-ULP IEEE-754 binary64 equivalence.
 */
void fvs_rattle_score_rows_base(
    double* out_ptr, size_t out_len,
    const double* q_ptr, size_t q_len,
    const double* flat_ptr, size_t flat_len,
    size_t d, size_t n);

void fvs_rattle_score_rows_opt(
    double* out_ptr, size_t out_len,
    const double* q_ptr, size_t q_len,
    const double* flat_ptr, size_t flat_len,
    size_t d, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* FVS_RATTLE_H */
