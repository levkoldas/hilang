use std::env;
use std::process;

fn matmul_sum(a: &[i64], b: &[i64], n: usize) -> i64 {
    let mut acc: i64 = 0;
    for row in 0..n {
        for col in 0..n {
            let mut d: i64 = 0;
            for k in 0..n {
                d = d.wrapping_add(a[row * n + k].wrapping_mul(b[k * n + col]));
            }
            acc = acc.wrapping_add(d);
        }
    }
    acc
}

fn main() {
    let k: i64 = env::args()
        .nth(1)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    let n: usize = 64;
    let sz = n * n;
    let mut a = vec![0_i64; sz];
    let mut b = vec![0_i64; sz];
    for i in 0..sz {
        a[i] = ((i as i64).wrapping_mul(7).wrapping_add(1_i64.wrapping_add(k))) & 63;
        b[i] = ((i as i64).wrapping_mul(7).wrapping_add(5_i64.wrapping_add(k))) & 63;
    }
    let mut acc: i64 = 0;
    for _ in 0..25 {
        acc = acc.wrapping_add(matmul_sum(&a, &b, n));
    }
    process::exit((acc & 255) as i32);
}
