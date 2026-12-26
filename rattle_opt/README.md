# Four-row compensated accumulation

Run `RATTLE_DSP=/path/to/rattle bash rattle_opt/scripts/check.sh` with a Rattle installation. This run used revision 2bf953f98f2ade10b7aca31f5a43814709d453fe. The Rattle model covers compensated row sums. The library tests exercise the Rust scoring path and the divisions by the norms.

Copy `harness/check_batch_perf.rs` into the crate's examples folder on each revision. Build with `cargo build --no-default-features --release --example check_batch_perf`. Run with `RAYON_NUM_THREADS=1 taskset -c 0 target/release/examples/check_batch_perf` or four threads and CPUs 0-3. Columns give rows, dimensions, a checksum of score bits and median nanoseconds over 51 calls.
