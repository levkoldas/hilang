use std::env;
use std::process;

#[inline(always)]
fn step(h: i64, i: i64) -> i64 {
    let x = h
        .wrapping_mul(6364136223846793005_i64)
        .wrapping_add(i.wrapping_add(1442695040888963407_i64));
    let b = (x.count_ones() as i64)
        .wrapping_add(x.leading_zeros() as i64)
        .wrapping_add((x | 1).trailing_zeros() as i64);
    (x ^ (x >> 17))
        .wrapping_add(b.wrapping_mul(31))
        .wrapping_add(i / 10)
}

fn main() {
    let k: i64 = env::args()
        .nth(1)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    let blks = 1500_i64.wrapping_add(k);
    let mut h = 123456789_i64.wrapping_add(k);
    let mut blk: i64 = 0;
    while blk < blks {
        let base = blk.wrapping_mul(2000);
        let mut i = base;
        let end = base.wrapping_add(2000);
        while i < end {
            h = step(h, i);
            i = i.wrapping_add(1);
        }
        blk = blk.wrapping_add(1);
    }
    process::exit((h & 255) as i32);
}
