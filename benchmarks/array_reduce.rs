use std::env;
use std::process;

fn sum_arr(a: &[u64]) -> u64 {
    let mut s: u64 = 0;
    for &x in a {
        s = s.wrapping_add(x);
    }
    s
}

fn mix_arr(a: &[u64]) -> u64 {
    let mut m: u64 = 0;
    for &x in a {
        m ^= x << 3;
    }
    m
}

fn main() {
    let mut k: i64 = env::args()
        .nth(1)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    if k < 0 {
        k = 0;
    }
    let n = (8193 + k) as usize;
    let mut a = vec![0_u64; n];
    for i in 0..n {
        a[i] = (i as u64).wrapping_mul(3).wrapping_add(7);
    }
    let mut acc: u64 = 0;
    for _ in 0..1500 {
        acc = acc.wrapping_add(sum_arr(&a)) ^ mix_arr(&a);
    }
    process::exit((acc & 255) as i32);
}
