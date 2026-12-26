# Target Sheet: `Dicklesworthstone/fast_vector_similarity`

## 1. Repository & Policy Rules
- **Upstream:** `Dicklesworthstone/fast_vector_similarity` (base branch `main`, pinned HEAD `38478b09275f8b7ccf4c61c51a339f79c9ca646d`)
- **License:** MIT (`LICENSE` + `Cargo.toml`). Non-copyleft.
- **AI Policy:** None stated (`AGENTS.md` only states never use GitHub Actions / use DSR locally — we do not touch CI).
- **Issue-first rule:** None.
- **Open PR conflicts:** None (0 open PRs).

## 2. Execution Targets & Build Matrix
- **Pure-Rust library build & test:** `cargo test --no-default-features --release` (default feature `python` builds PyO3 extension).
- **Target APIs:** `CosineIndex::scores`, `CosineIndex::scores_many`, `SimilarityIndex::scores`, `SimilarityIndex::scores_many`, `SimilarityIndex::scores_index` (for `CosineSimilarity` and `PearsonCorrelation` on standard contiguous corpora).
- **Strict compatibility invariant:** `tests/cosine_index.rs` and `src/index_io.rs` require exact bit-for-bit (`to_bits()`) parity between `CosineIndex::scores`, `cosine_similarity`, and `batch_similarity`, and exact validation of saved prepared coordinates and compensated norms.

## 3. Target Kernel & Optimization
- **Target:** `PreparedCosine::score_prepared` (`src/cosine.rs`) called in row loops from `SimilarityIndex::scores` and `SimilarityIndex::score_query_rows` (`src/index.rs`).
- **Bottleneck:** Single-row `CompensatedSum::add` has a ~12-cycle loop-carried dependency chain on `(sum, correction)` per element.
- **Optimization:** 4-row lockstep AVX2 (`__m256d`) Neumaier compensated dot product (`PreparedCosine::score_prepared_rows`) with 4x4 register transposition and runtime `is_x86_feature_detected!("avx2")` dispatch, zero FMA contraction, and exact scalar fallback for non-AVX2 targets, tail rows, and invalid/non-positive norms.

## 4. Numerical Contract
- **Regime B (Bit-Exact IEEE-754 binary64, 0 ULP, identical `to_bits()`):** every row executes the exact same left-to-right `CompensatedSum::add(q[j] * row[j])` sequence (`_mm256_mul_pd` + `_mm256_add_pd` + `_mm256_cmp_pd::<_CMP_GE_OQ>` + `_mm256_blendv_pd`, no FMA), preserving exact cancellation (`[1e16, 1.0, -1e16]`), subnormals, NaNs, and tie order.
