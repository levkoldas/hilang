use std::env;
use std::process;

#[inline(always)]
fn mix(a: i64, b: i64) -> i64 {
    (a.wrapping_add(b) ^ (a >> 3)).wrapping_add(1)
}

fn fib(mut n: i64, mut a: i64, mut b: i64) -> i64 {
    while n > 0 {
        let next = mix(a, b);
        a = b;
        b = next;
        n -= 1;
    }
    a
}

fn main() {
    let k: i64 = env::args()
        .nth(1)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    let reps = 40000_i64.wrapping_add(k);
    let n = 90_i64.wrapping_add(k & 7);
    let mut acc: i64 = 0;
    let mut r = reps;
    while r > 0 {
        acc = acc.wrapping_add(fib(n, r & 15, 1));
        r -= 1;
    }
    process::exit((acc & 255) as i32);
}
