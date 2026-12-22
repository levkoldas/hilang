//! Property-based testing for `@[property]` functions (`Int`/`Nat`/`Bool` -> `Bool`)
//! with deterministic PCG generation, boundary inputs, MIR interpreter + native
//! agreement, and counterexample shrinking toward `0` / `false`.

use hi_compiler::Program as CompilerProgram;
use hi_syntax::{Decl, File};

use crate::error::Case;
use crate::source::{
    Program, first_error_text, has_attr, int_literal, param_kind, parse_int_literal, parse_source,
    runtime_binders, with_entry,
};

/// Interpreter fuel limit per property batch.
pub const PROPERTY_FUEL: usize = 200_000_000;

/// Boundary `Int` values tried first for every integer parameter.
pub const BOUNDARY_INTS: &[i64] = &[
    0,
    1,
    -1,
    2,
    -2,
    7,
    -7,
    100,
    -100,
    (1_i64 << 31) - 1,
    -(1_i64 << 31),
    i64::MAX,
    i64::MIN,
];

/// Deterministic PCG-XSH-RR 32-bit/64-bit PRNG (zero external dependencies).
#[derive(Debug, Clone)]
pub(crate) struct PcgRng {
    state: u64,
    inc: u64,
}

impl PcgRng {
    pub(crate) fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (stream << 1) | 1,
        };
        let _ = rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        let _ = rng.next_u32();
        rng
    }

    pub(crate) fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let hi = u64::from(self.next_u32());
        let lo = u64::from(self.next_u32());
        (hi << 32) | lo
    }

    pub(crate) fn next_i64(&mut self) -> i64 {
        self.next_u64() as i64
    }

    pub(crate) fn gen_range_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() % (upper as u64)) as usize
    }

    pub(crate) fn gen_range_i64(&mut self, upper: i64) -> i64 {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() % (upper as u64)) as i64
    }
}

/// Tests every `@[property]` function of `p` with `cases` admitted inputs
/// (defaulting to 100 when `cases == 0`) seeded by `seed`.
#[must_use]
pub fn properties(p: &Program, cases: usize, seed: u64) -> Vec<Case> {
    let cases = if cases == 0 { 100 } else { cases };
    let path_str = p.path.to_string_lossy().into_owned();
    let f = match parse_source(&p.src) {
        Ok(file) => file,
        Err(e) => return vec![Case::fail(path_str, "property", "", e.to_string())],
    };

    let mut out = Vec::new();
    for d in &f.decls {
        if !has_attr(d, "property") {
            continue;
        }
        let name = format!("{path_str}:{}", d.name);
        out.push(check_property(p, &f, d, &name, cases, seed));
    }
    out
}

fn check_property(
    p: &Program,
    f: &File,
    d: &Decl,
    name: &str,
    cases: usize,
    seed: u64,
) -> Case {
    let binders = runtime_binders(d);
    let mut kinds = Vec::with_capacity(binders.len());
    for b in &binders {
        match param_kind(b.ty.as_ref()) {
            Some(k) => kinds.push(k),
            None => {
                return Case::skip(
                    name,
                    "property",
                    "",
                    format!(
                        "parameter {} has no generator (Int, Nat and Bool have)",
                        b.name
                    ),
                );
            }
        }
    }

    let mut rng = PcgRng::new(seed, 0x4859);
    let mut admitted: Vec<Vec<String>> = Vec::with_capacity(cases);
    let mut discarded = 0usize;

    for n in 0..(4 * cases) {
        if admitted.len() >= cases {
            break;
        }
        let args: Vec<String> = kinds
            .iter()
            .enumerate()
            .map(|(i, &k)| gen_arg(&mut rng, k, n, i))
            .collect();
        if admits(p, f, d, &args) {
            admitted.push(args);
        } else {
            discarded += 1;
        }
    }

    if admitted.is_empty() {
        return Case::fail(
            name,
            "property",
            "",
            format!(
                "no generated input satisfies the parameters' refinements ({discarded} discarded)"
            ),
        );
    }

    // Check in batches of 200 (exit status k+1 fits comfortably in POSIX 8-bit exit code).
    for batch in admitted.chunks(200) {
        match run_property_batch(p, f, d, batch) {
            Err(e) => return Case::fail(name, "property", "", e),
            Ok((interp, native)) if interp != native => {
                return Case::fail(
                    name,
                    "property",
                    "",
                    format!("interpreter and native binary disagree: {interp} vs {native}"),
                );
            }
            Ok((interp, _)) if interp != 0 => {
                let idx = (interp - 1) as usize;
                let orig = &batch[idx];
                let shrunk = shrink(p, f, d, &kinds, orig);
                return Case::fail(
                    name,
                    "property",
                    "",
                    format!(
                        "falsified by {} {} (shrunk from {})",
                        d.name,
                        shrunk.join(" "),
                        orig.join(" ")
                    ),
                );
            }
            Ok(_) => {}
        }
    }

    Case::pass(
        name,
        "property",
        "",
        format!(
            "{} inputs held under the interpreter and natively ({discarded} discarded by refinements)",
            admitted.len()
        ),
    )
}

fn gen_arg(rng: &mut PcgRng, kind: &str, n: usize, param_idx: usize) -> String {
    let boundary = n < BOUNDARY_INTS.len();
    let b = BOUNDARY_INTS[(n + 3 * param_idx) % BOUNDARY_INTS.len()];
    match kind {
        "bool" => {
            if boundary {
                if (n + param_idx).is_multiple_of(2) {
                    "true".to_owned()
                } else {
                    "false".to_owned()
                }
            } else if rng.gen_range_usize(2) == 0 {
                "true".to_owned()
            } else {
                "false".to_owned()
            }
        }
        "nat" => {
            if boundary {
                int_literal(b.max(0))
            } else {
                int_literal(rng.gen_range_i64(1 << 20))
            }
        }
        _ => {
            if boundary {
                int_literal(b)
            } else {
                int_literal(rng.gen_range_i64(1 << 21) - (1 << 20))
            }
        }
    }
}

fn call_expr(d: &Decl, args: &[String]) -> String {
    if args.is_empty() {
        d.name.clone()
    } else {
        format!("{} {}", d.name, args.join(" "))
    }
}

fn admits(p: &Program, f: &File, d: &Decl, args: &[String]) -> bool {
    let src = with_entry(&p.src, f, &format!("fn hi_main : Bool = {}", call_expr(d, args)));
    let mut o = p.opt.clone();
    o.source_path = Some(p.path.clone());
    CompilerProgram::frontend(&src, &o).is_ok()
}

fn property_program(p: &Program, f: &File, d: &Decl, inputs: &[Vec<String>]) -> Vec<u8> {
    let mut body = "0".to_owned();
    for (k, args) in inputs.iter().enumerate().rev() {
        body = format!("if {} then {body} else {}", call_expr(d, args), k + 1);
    }
    with_entry(&p.src, f, &format!("fn hi_main : Int = {body}"))
}

fn run_property_batch(
    p: &Program,
    f: &File,
    d: &Decl,
    inputs: &[Vec<String>],
) -> Result<(i32, i32), String> {
    let src = property_program(p, f, d, inputs);
    let mut o = p.opt.clone();
    o.source_path = Some(p.path.clone());
    let (res, _) = hi_compiler::interpret(&src, &o, &[], PROPERTY_FUEL).map_err(|e| {
        format!(
            "interpreter: {e}: {}",
            first_error_text(&e.diagnostics, &e.message)
        )
    })?;
    if res.trapped {
        return Err("the property traps under the interpreter".to_owned());
    }
    let mut prog = p.unshared();
    prog.src = src;
    let out = prog.native(&[]).map_err(|e| format!("native: {e}"))?;
    Ok((res.exit as i32, out.exit))
}

/// Shrinks a falsifying counterexample toward `0` / `false` for up to 64 rounds.
fn shrink(p: &Program, f: &File, d: &Decl, kinds: &[&str], args: &[String]) -> Vec<String> {
    let mut cur = args.to_vec();
    let fails = |cand: &[String]| -> bool {
        if !admits(p, f, d, cand) {
            return false;
        }
        let src = property_program(p, f, d, &[cand.to_vec()]);
        let mut o = p.opt.clone();
        o.source_path = Some(p.path.clone());
        match hi_compiler::interpret(&src, &o, &[], PROPERTY_FUEL) {
            Ok((res, _)) => !res.trapped && res.exit == 1,
            Err(_) => false,
        }
    };

    for _ in 0..64 {
        let mut improved = false;
        for (i, &k) in kinds.iter().enumerate() {
            for smaller in shrink_candidates(k, &cur[i]) {
                let mut cand = cur.clone();
                cand[i] = smaller;
                if fails(&cand) {
                    cur = cand;
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            break;
        }
    }
    cur
}

fn shrink_candidates(kind: &str, arg: &str) -> Vec<String> {
    if kind == "bool" {
        return if arg == "true" {
            vec!["false".to_owned()]
        } else {
            Vec::new()
        };
    }
    let Some(v) = parse_int_literal(arg) else {
        return Vec::new();
    };
    if v == 0 {
        return Vec::new();
    }
    let mut out = vec!["0".to_owned(), int_literal(v / 2)];
    if v > 0 {
        out.push(int_literal(v - 1));
    } else {
        out.push(int_literal(v + 1));
    }
    out
}
