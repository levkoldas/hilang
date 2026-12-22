//! Target architecture parsing, CPU feature profiles, and `/proc/cpuinfo`
//! intersection detection for `--target-cpu=native`.

use std::fmt;

use crate::types::{Features, MirError, Target};

struct FeatureInfo {
    bit: Features,
    name: &'static str,
    arch: Target,
    cpuinfo: &'static str,
}

const FEATURE_CATALOGUE: &[FeatureInfo] = &[
    FeatureInfo { bit: Features::POPCNT, name: "popcnt", arch: Target::X86_64, cpuinfo: "popcnt" },
    FeatureInfo { bit: Features::LZCNT, name: "lzcnt", arch: Target::X86_64, cpuinfo: "abm" },
    FeatureInfo { bit: Features::BMI1, name: "bmi1", arch: Target::X86_64, cpuinfo: "bmi1" },
    FeatureInfo { bit: Features::BMI2, name: "bmi2", arch: Target::X86_64, cpuinfo: "bmi2" },
    FeatureInfo { bit: Features::AVX2, name: "avx2", arch: Target::X86_64, cpuinfo: "avx2" },
    FeatureInfo { bit: Features::LSE, name: "lse", arch: Target::AArch64, cpuinfo: "atomics" },
    FeatureInfo { bit: Features::CSSC, name: "cssc", arch: Target::AArch64, cpuinfo: "cssc" },
    FeatureInfo { bit: Features::ZBA, name: "zba", arch: Target::RiscV64, cpuinfo: "zba" },
    FeatureInfo { bit: Features::ZBB, name: "zbb", arch: Target::RiscV64, cpuinfo: "zbb" },
    FeatureInfo { bit: Features::ZICOND, name: "zicond", arch: Target::RiscV64, cpuinfo: "zicond" },
    FeatureInfo { bit: Features::IBT, name: "ibt", arch: Target::X86_64, cpuinfo: "ibt" },
    FeatureInfo { bit: Features::SHSTK, name: "shstk", arch: Target::X86_64, cpuinfo: "user_shstk" },
    FeatureInfo { bit: Features::ZICBOP, name: "zicbop", arch: Target::RiscV64, cpuinfo: "zicbop" },
    FeatureInfo { bit: Features::V, name: "v", arch: Target::RiscV64, cpuinfo: "v" },
    FeatureInfo { bit: Features::THREADS, name: "threads", arch: Target::Wasm32, cpuinfo: "" },
];

struct CpuLevel {
    name: &'static str,
    arch: Target,
    features: Features,
}

/// All 9 named CPU profiles accepted by `--target-cpu`.
const CPU_LEVELS: &[CpuLevel] = &[
    CpuLevel {
        name: "x86-64",
        arch: Target::X86_64,
        features: Features::empty(),
    },
    CpuLevel {
        name: "x86-64-v2",
        arch: Target::X86_64,
        features: Features::POPCNT,
    },
    CpuLevel {
        name: "x86-64-v3",
        arch: Target::X86_64,
        features: Features::POPCNT
            .union(Features::LZCNT)
            .union(Features::BMI1)
            .union(Features::BMI2)
            .union(Features::AVX2),
    },
    CpuLevel {
        name: "armv8-a",
        arch: Target::AArch64,
        features: Features::empty(),
    },
    CpuLevel {
        name: "armv8.1-a",
        arch: Target::AArch64,
        features: Features::LSE,
    },
    CpuLevel {
        name: "armv8.9-a",
        arch: Target::AArch64,
        features: Features::LSE.union(Features::CSSC),
    },
    CpuLevel {
        name: "rv64gc",
        arch: Target::RiscV64,
        features: Features::empty(),
    },
    CpuLevel {
        name: "rva22u64",
        arch: Target::RiscV64,
        features: Features::ZBA.union(Features::ZBB).union(Features::ZICBOP),
    },
    CpuLevel {
        name: "rva23u64",
        arch: Target::RiscV64,
        features: Features::ZBA
            .union(Features::ZBB)
            .union(Features::ZICOND)
            .union(Features::ZICBOP)
            .union(Features::V),
    },
];

/// CET features on x86-64 (do not affect ISA micro-architecture level).
pub const CET_FEATURES: Features = Features::IBT.union(Features::SHSTK);

/// Parses a target name or triple into a [`Target`].
pub fn parse_target(s: &str) -> Result<Target, MirError> {
    match s {
        "x86_64" | "x86_64-unknown-linux-gnu" | "x86_64-unknown-none-elf" => Ok(Target::X86_64),
        "aarch64" | "aarch64-unknown-linux-gnu" | "aarch64-unknown-none-elf" => Ok(Target::AArch64),
        "riscv64" | "riscv64-unknown-linux-gnu" | "riscv64-unknown-none-elf" => Ok(Target::RiscV64),
        "bpf" | "bpfel-unknown-none" => Ok(Target::Bpf),
        "wasm32" | "wasm32-wasi" | "wasm32-wasi-threads" => Ok(Target::Wasm32),
        "wasm64" | "wasm64-wasi" => Ok(Target::Wasm64),
        _ => Err(MirError::msg(format!("backend: unsupported target {s:?}"))),
    }
}

/// Reports whether `t` accepts a `--target-cpu` specification.
pub const fn has_cpu(t: Target) -> bool {
    matches!(t, Target::X86_64 | Target::AArch64 | Target::RiscV64)
}

/// Returns the fixed feature set implied by a target triple without CPU selection.
pub fn fixed_features(triple: &str) -> Features {
    if triple == "wasm32-wasi-threads" {
        Features::THREADS
    } else {
        Features::empty()
    }
}

/// Returns all features belonging to target architecture `t`.
pub fn arch_features(t: Target) -> Features {
    let mut f = Features::empty();
    for info in FEATURE_CATALOGUE {
        if info.arch == t {
            f |= info.bit;
        }
    }
    f
}

impl Features {
    /// Lists the feature names enabled in `self` in catalogue order.
    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for info in FEATURE_CATALOGUE {
            if self.contains(info.bit) {
                out.push(info.name);
            }
        }
        out
    }
}

impl fmt::Display for Features {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = self.names();
        f.write_str(&names.join(","))
    }
}

fn lookup_feature(t: Target, name: &str) -> Result<Features, MirError> {
    for info in FEATURE_CATALOGUE {
        if info.arch == t && info.name == name {
            return Ok(info.bit);
        }
    }
    let known = arch_features(t).names().join(", ");
    Err(MirError::msg(format!(
        "unknown {t} CPU feature {name:?} (known: {known})"
    )))
}

/// Resolves a `--target-cpu` specification for target `t`.
///
/// Format: `<base>[,+feat,-feat,...]` where `<base>` is `"native"` or one of the
/// 9 named profiles. When `native` is `None`, `"native"` reads `/proc/cpuinfo`.
pub fn parse_cpu<F>(t: Target, spec: &str, native: Option<F>) -> Result<Features, MirError>
where
    F: FnOnce() -> Result<Features, MirError>,
{
    if !has_cpu(t) {
        return Err(MirError::msg(format!(
            "target {t} has no CPU choice: its instruction set is fixed by the triple"
        )));
    }
    let mut parts = spec.split(',');
    let base = parts.next().unwrap_or("");
    let mut f = if base == "native" {
        let host = match native {
            Some(func) => func()?,
            None => native_features(t)?,
        };
        host & arch_features(t)
    } else if let Some(level) = CPU_LEVELS.iter().find(|l| l.arch == t && l.name == base) {
        level.features
    } else {
        let valid: Vec<&str> = CPU_LEVELS
            .iter()
            .filter(|l| l.arch == t)
            .map(|l| l.name)
            .collect();
        return Err(MirError::msg(format!(
            "unknown {t} CPU {base:?} (want native or one of {})",
            valid.join(", ")
        )));
    };

    for edit in parts {
        if edit.len() < 2 || (!edit.starts_with('+') && !edit.starts_with('-')) {
            return Err(MirError::msg(format!(
                "CPU feature edit {edit:?} must be +feature or -feature"
            )));
        }
        let bit = lookup_feature(t, &edit[1..])?;
        if edit.starts_with('+') {
            f |= bit;
        } else {
            f.remove(bit);
        }
    }
    Ok(f)
}

/// Reads the host CPU features for `t` by intersecting every core in `/proc/cpuinfo`.
pub fn native_features(t: Target) -> Result<Features, MirError> {
    let text = std::fs::read_to_string("/proc/cpuinfo")
        .map_err(|e| MirError::msg(format!("failed to read /proc/cpuinfo: {e}")))?;
    cpuinfo_features(t, &text)
}

/// Parses Linux `/proc/cpuinfo` text and returns the intersection of features
/// across all processors listed (safe for heterogeneous big.LITTLE / P+E cores).
pub fn cpuinfo_features(t: Target, cpuinfo: &str) -> Result<Features, MirError> {
    let key = match t {
        Target::X86_64 => "flags",
        Target::AArch64 => "Features",
        Target::RiscV64 => "isa",
        _ => return Err(MirError::msg(format!("target {t} has no CPU choice"))),
    };

    let mut mask = arch_features(t);
    let mut seen = false;
    let mut previous = "";

    for line in cpuinfo.lines() {
        let Some((lhs, rhs)) = line.split_once(':') else {
            continue;
        };
        if lhs.trim() != key {
            continue;
        }
        if seen && rhs == previous {
            continue;
        }
        seen = true;
        previous = rhs;

        let mut cpu = Features::empty();
        if t == Target::RiscV64 {
            let trimmed = rhs.trim().to_ascii_lowercase();
            let (base, ext) = trimmed.split_once('_').unwrap_or((&trimmed, ""));
            if let Some(letters) = base.strip_prefix("rv64") {
                for ch in letters.chars() {
                    if ch == 'v' {
                        cpu |= Features::V;
                    }
                }
            }
            for word in ext.split('_') {
                cpu |= cpuinfo_word_mask(t, word);
            }
        } else {
            for word in rhs.split_whitespace() {
                cpu |= cpuinfo_word_mask(t, word);
                if (cpu & mask) == mask {
                    break;
                }
            }
        }
        mask &= cpu;
        if mask.is_empty() {
            break;
        }
    }

    if !seen {
        return Err(MirError::msg(format!(
            "/proc/cpuinfo has no {key:?} line for {t}"
        )));
    }
    Ok(mask)
}

fn cpuinfo_word_mask(t: Target, word: &str) -> Features {
    let mut out = Features::empty();
    for info in FEATURE_CATALOGUE {
        if info.arch == t && !info.cpuinfo.is_empty() && info.cpuinfo == word {
            out |= info.bit;
        }
    }
    out
}

/// Computes the x86-64 micro-architecture ISA level (1..=3) required by `f`.
pub fn x86_isa_level(mut f: Features) -> u32 {
    f.remove(CET_FEATURES);
    let mut level = 1u32;
    for l in CPU_LEVELS {
        if l.arch != Target::X86_64 {
            continue;
        }
        if (f - l.features).is_empty() {
            return level;
        }
        level += 1;
    }
    level
}
