use std::env;
use std::process;

fn steps(mut n: i64) -> i64 {
    let mut acc: i64 = 0;
    while n > 1 {
        if (n & 1) == 0 {
            n >>= 1;
        } else {
            n = n.wrapping_mul(3).wrapping_add(1);
        }
        acc = acc.wrapping_add(1);
    }
    acc
}

fn main() {
    let k: i64 = env::args()
        .nth(1)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    let limit = 60000_i64.wrapping_add(k);
    let mut acc: i64 = 0;
    let mut i: i64 = 1;
    while i <= limit {
        acc = acc.wrapping_add(steps(i));
        i = i.wrapping_add(1);
    }
    process::exit((acc & 255) as i32);
}
