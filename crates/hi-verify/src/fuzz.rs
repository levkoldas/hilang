//! Coverage-guided fuzzing (`--profile-generate`) with 6 integer mutators,
//! 2-second per-run timeout, documented trap acceptance (70..=76), and
//! signal-based crash detection.

use std::collections::BTreeSet;
use std::time::Duration;

use crate::cross::skip_or_fail;
use crate::error::Case;
use crate::exec::{host_triple, run_binary_for};
use crate::property::{BOUNDARY_INTS, PcgRng};
use crate::source::{Program, entry_decl, param_kind, parse_source, runtime_binders};

/// Per-execution timeout bounding one fuzz run.
pub const FUZZ_TIMEOUT: Duration = Duration::from_secs(2);

/// Binary `hilang.profile` header magic and word count (`magic`, `digest`, `count`).
pub const PROFILE_MAGIC: u64 = 0x0031_504c_4948;
const PROFILE_HEADER_WORDS: usize = 3;

/// Parses a `hilang.profile` buffer and returns `(hit_blocks, total_blocks)`.
///
/// Accepts both the headered binary format (`magic = PROFILE_MAGIC`, `digest`,
/// `count`, followed by `count` little-endian `u64` counters) and the raw
/// little-endian `u64` counter array emitted by `hi_mir::instrument_profile`.
pub fn parse_coverage(profile: &[u8]) -> Result<(BTreeSet<usize>, usize), String> {
    if profile.is_empty() || !profile.len().is_multiple_of(8) {
        return Err(format!("profile of {} bytes is malformed", profile.len()));
    }
    let word = |i: usize| -> u64 {
        let off = 8 * i;
        u64::from_le_bytes(profile[off..off + 8].try_into().unwrap())
    };
    let words = profile.len() / 8;
    if words >= PROFILE_HEADER_WORDS && word(0) == PROFILE_MAGIC {
        let n = word(2) as usize;
        if words != PROFILE_HEADER_WORDS + n {
            return Err(format!("profile holds {words} words for {n} counters"));
        }
        let mut hit = BTreeSet::new();
        for i in 0..n {
            if word(PROFILE_HEADER_WORDS + i) != 0 {
                hit.insert(i);
            }
        }
        return Ok((hit, n));
    }

    let mut hit = BTreeSet::new();
    for i in 0..words {
        if word(i) != 0 {
            hit.insert(i);
        }
    }
    Ok((hit, words))
}

/// Runs coverage-guided fuzzing on a program whose entry accepts one `Int`/`Nat`
/// parameter via `argv[1]`.
#[must_use]
pub fn fuzz(p: &Program, iterations: usize, seed: u64) -> Vec<Case> {
    let iterations = if iterations == 0 { 64 } else { iterations };
    let name = p.path.to_string_lossy().into_owned();
    let f = match parse_source(&p.src) {
        Ok(file) => file,
        Err(e) => return vec![Case::fail(name, "fuzz", "", e.to_string())],
    };
    let Some(entry) = entry_decl(&f) else {
        return Vec::new();
    };
    let binders = runtime_binders(entry);
    if binders.len() != 1 {
        return Vec::new();
    }
    let Some(kind) = param_kind(binders[0].ty.as_ref()) else {
        return Vec::new();
    };
    if kind == "bool" {
        return Vec::new();
    }

    let host = match host_triple() {
        Ok(h) => h,
        Err(e) => return vec![Case::fail(name, "fuzz", "", e.to_string())],
    };
    let bin = match p.build(&host, Some(&|o| o.profile_generate = true)) {
        Ok(b) => b,
        Err(e) => return skip_or_fail(name, "fuzz", "", &e),
    };

    let mut rng = PcgRng::new(seed, 0x4655_5a5a);
    let mut state = FuzzState {
        corpus: BOUNDARY_INTS.to_vec(),
        seen: BTreeSet::new(),
        total_blocks: 0,
        crashes: Vec::new(),
        slow: 0,
    };

    for &v in BOUNDARY_INTS {
        if let Err(e) = state.try_input(&host, &bin, v) {
            return vec![Case::fail(name, "fuzz", "", e)];
        }
    }
    for _ in 0..iterations {
        let base = state.corpus[rng.gen_range_usize(state.corpus.len())];
        let v = mutate(&mut rng, base);
        if let Err(e) = state.try_input(&host, &bin, v) {
            return vec![Case::fail(name, "fuzz", "", e)];
        }
    }

    let summary = format!(
        "{} runs, {}/{} blocks covered, corpus {}, {} slower than {}s",
        BOUNDARY_INTS.len() + iterations,
        state.seen.len(),
        state.total_blocks,
        state.corpus.len(),
        state.slow,
        FUZZ_TIMEOUT.as_secs()
    );
    if !state.crashes.is_empty() {
        vec![Case::fail(
            name,
            "fuzz",
            "",
            format!(
                "{} crash(es), first {}; {summary}",
                state.crashes.len(),
                state.crashes[0]
            ),
        )]
    } else {
        vec![Case::pass(name, "fuzz", "", summary)]
    }
}

struct FuzzState {
    corpus: Vec<i64>,
    seen: BTreeSet<usize>,
    total_blocks: usize,
    crashes: Vec<String>,
    slow: usize,
}

impl FuzzState {
    fn try_input(&mut self, host: &str, bin: &[u8], v: i64) -> Result<(), String> {
        let arg = v.to_string();
        match run_binary_for(FUZZ_TIMEOUT, host, bin, &[arg.as_str()]) {
            Err(e) if e.is_timeout() => {
                // Input controlled loop bound: slow, not a crash.
                self.slow += 1;
                Ok(())
            }
            Err(e) => {
                self.crashes.push(format!("{v}: {e}"));
                Ok(())
            }
            Ok(out) => {
                if let Some(sig) = &out.signal {
                    self.crashes.push(format!("{v}: {sig}"));
                    return Ok(());
                }
                // Documented traps (70..=76) are valid behavior, not crashes.
                if (70..=76).contains(&out.exit) {
                    return Ok(());
                }
                let Some(prof) = out.profile.as_deref() else {
                    return Ok(());
                };
                let (hit, n) = parse_coverage(prof)?;
                self.total_blocks = n;
                let mut grew = false;
                for b in hit {
                    if self.seen.insert(b) {
                        grew = true;
                    }
                }
                if grew {
                    self.corpus.push(v);
                }
                Ok(())
            }
        }
    }
}

/// Applies one of 6 integer mutations to `v`.
fn mutate(rng: &mut PcgRng, v: i64) -> i64 {
    match rng.gen_range_usize(6) {
        0 => v.wrapping_add(rng.gen_range_i64(17) - 8),
        1 => v ^ (1_i64.wrapping_shl(rng.gen_range_usize(64) as u32)),
        2 => v.wrapping_neg(),
        3 => v.wrapping_mul(rng.gen_range_i64(5) - 2),
        4 => v.wrapping_div(rng.gen_range_i64(7) + 1),
        _ => rng.next_i64(),
    }
}
