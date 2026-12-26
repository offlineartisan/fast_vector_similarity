# Flow Ledger: `Dicklesworthstone/fast_vector_similarity`

## 1. Target & Policy Audit
- **Upstream:** `Dicklesworthstone/fast_vector_similarity` (`main` @ `38478b09275f8b7ccf4c61c51a339f79c9ca646d`)
- **Effective license:** MIT (`LICENSE` + `Cargo.toml`). Non-copyleft.
- **AI policy:** None stated (`AGENTS.md` only bans GitHub Actions in favor of DSR; no CI files are touched).
- **Issue-first rule:** None.
- **Open PR conflicts:** None (0 open PRs).
- **Target kernel:** `PreparedCosine::score_prepared` (`src/cosine.rs`) called from `SimilarityIndex::scores` and `SimilarityIndex::score_query_rows` (`src/index.rs`) for `CosineIndex` and `SimilarityIndex` (`CosineSimilarity` & `PearsonCorrelation`).

## 2. Numerical Contract
- **Regime B (Bit-Exact IEEE-754 binary64, 0 ULP, identical `to_bits()`):** every row executes the exact same left-to-right `CompensatedSum::add(q[j] * row[j])` Neumaier sequence (`_mm256_mul_pd` + `_mm256_add_pd` + `_mm256_cmp_pd::<_CMP_GE_OQ>` + `_mm256_blendv_pd`, zero FMA contraction), preserving exact `to_bits()` parity with `cosine_similarity`, `batch_similarity`, and `index_io.rs` snapshot validation.

## 3. Rattle Formal Verification (0 Axioms)
- `//base:fvs_base_test`: **PASSED** (0 axioms) — verifies `neumaier_step64`, `neumaier_dot_base`, and `score_rows_base` against `neumaier_dot64`.
- `//opt:fvs_opt_test`: **PASSED** (0 axioms) — verifies 4-lane AVX2 `f64x4` `neumaier_step_f64x4` + `neumaier_dot4_avx2` + `score_rows_opt` produce the exact same canonical IEEE-754 binary64 output (`0 ULP`) as `fvs_base::score_rows_base` for all `n, d` with `n * d <= flat.len()`, reusing `@rattle_dsp_proofs//dsp_core` (`SimdLanes64`, `store_f64x4`).
- `//:fvs_bridge` + `//:libfvs_rattle.so`: **BUILT & VERIFIED** (0 axioms, 0 `ud2` in kernel bodies, 0 `dup_scan.py` duplicates against `dsp_core`).
- **Planted-bug check:** Swapping `mask.select(val, sum)` to `mask.select(sum, val)` in `opt/src/lib.rt` rejected by `bazel test //opt:fvs_opt_test`; clean body passed `--nocache_test_results`.

## 4. Direct FFI & End-to-End Rust Measurements
Host: AMD Ryzen 9 7900X3D (x86-64 Linux), `rustc` default `--release` (no `-C target-cpu=native`), pinned CPU-0 (`RAYON_NUM_THREADS=1 taskset -c 0`) and 4-thread Rayon (`RAYON_NUM_THREADS=4`).

### Direct C FFI Parity & Microbenchmark (`gcc -O3 -ffp-contract=off`, pinned CPU-0)
- `PARITY_OK: 0 ULP bit-exact across 10 shapes (C ref == rattle_base == rattle_opt)`
- `(1000 x  64)`: `rattle_base=64.1us`, `rattle_opt=30.7us` (**2.09x**)
- `(1000 x 256)`: `rattle_base=389.0us`, `rattle_opt=131.6us` (**2.95x**)
- `(1000 x 768)`: `rattle_base=1032.6us`, `rattle_opt=367.5us` (**2.81x**)

### End-to-End Rust Benchmark (`cargo build --no-default-features --release`)
| Workload | Threads | Shipped (`main`) | Native AVX2 4-row | Speedup |
|---|---:|---:|---:|---:|
| `CosineIndex::scores (1000 x 64)` | 1 (CPU-0) | 86.5 us | 26.8 us | **3.23x** |
| `CosineIndex::scores (1000 x 256)` | 1 (CPU-0) | 306.9 us | 76.6 us | **4.01x** |
| `CosineIndex::scores (1000 x 768)` | 1 (CPU-0) | 884.1 us | 213.3 us | **4.14x** |
| `CosineIndex::scores (4000 x 256)` | 1 (CPU-0) | 1200.0 us | 284.8 us | **4.21x** |
| `Pearson scores_many (32 x 1000 x 256)` | 1 (CPU-0) | 9.58 ms | 2.00 ms | **4.79x** |
| `CosineIndex::scores (1000 x 64)` | 4 (Rayon) | 31.9 us | 12.6 us | **2.53x** |
| `CosineIndex::scores (1000 x 256)` | 4 (Rayon) | 99.2 us | 22.1 us | **4.49x** |
| `CosineIndex::scores (1000 x 768)` | 4 (Rayon) | 287.2 us | 53.2 us | **5.40x** |
| `CosineIndex::scores (4000 x 256)` | 4 (Rayon) | 298.9 us | 68.1 us | **4.39x** |
| `Pearson scores_many (32 x 1000 x 256)` | 4 (Rayon) | 2.22 ms | 0.48 ms | **4.63x** |
