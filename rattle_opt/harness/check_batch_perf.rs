use fast_vector_similarity::CosineIndex;
use ndarray::{Array1, Array2};
use std::{hint::black_box, time::Instant};
fn main() {
    for (n, d) in [
        (1, 64),
        (64, 128),
        (255, 256),
        (256, 256),
        (1000, 64),
        (1000, 256),
        (1000, 768),
        (4000, 256),
    ] {
        let a = Array2::from_shape_fn((n, d), |(i, j)| ((i * 97 + j * 23) % 991) as f64 - 432.0);
        let q = Array1::from_shape_fn(d, |i| (i % 17) as f64 - 8.0);
        let ix = CosineIndex::new(&a);
        let mut ts = Vec::new();
        let h = ix
            .scores(&q)
            .iter()
            .fold(0u64, |h, x| h.rotate_left(5) ^ x.to_bits());
        for _ in 0..51 {
            let t = Instant::now();
            black_box(ix.scores(black_box(&q)));
            ts.push(t.elapsed().as_nanos());
        }
        ts.sort();
        println!("{n} {d} {h} {}", ts[25]);
    }
}
