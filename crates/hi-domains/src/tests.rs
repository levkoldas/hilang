//! Comprehensive crate-wide integration tests for `hi-domains`:
//! - 529-pass inventory & `docs/spec/implementation.md` parity
//! - Mechanism & DomainClass counts (`20` frontend, `14` core, `452` domain, `41` backend, `2` none)
//! - All 44 `--emit` domain artifacts
//! - Topological dependency ordering & optimization plans (`opt = 0..=4`)
//! - Independent pass certificate verification & tamper detection
//! - Rayon-parallel `run_midend_pipeline` determinism & kernel re-admission
//! - Full sweep of all 187 `E.PASS` reject fixtures in `testdata/reject/*.hi`
//! - Full sweep of positive domain fixtures in `testdata/*.hi`

use std::collections::BTreeMap;
use std::path::PathBuf;

use hi_base::Module;
use hi_hash::Hash;

use super::*;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn elaborate_src(src: &str) -> Module {
    let bytes = src.as_bytes();
    hi_core::elaborate(bytes, Hash::bytes(bytes)).expect("elaborate")
}

#[test]
fn spec_matches_implementation_md_byte_for_byte() {
    let doc_path = repo_root().join("docs/spec/implementation.md");
    let doc = std::fs::read_to_string(&doc_path).expect("read docs/spec/implementation.md");
    let extracted = extract_specs(&doc).expect("extract specs");
    assert_eq!(extracted.len(), TOTAL_PASS_COUNT);
    assert_eq!(
        extracted.as_slice(),
        pass_specs(),
        "extracted specs must match passes.json"
    );
    let rendered = canonical_json(&extracted).expect("canonical json");
    let roundtrip: Vec<PassSpec> = serde_json::from_slice(&rendered).expect("roundtrip json");
    assert_eq!(roundtrip.len(), TOTAL_PASS_COUNT);
    assert_eq!(frontend_names().len(), FRONTEND_COUNT);
    assert_eq!(midend_names().len(), MIDEND_COUNT);
    assert_eq!(all_names().len(), 529);
    for name in all_names() {
        assert!(explain(name).is_some(), "missing explain() for {name}");
    }
}

#[test]
fn inventory_mechanism_class_and_emitter_counts() {
    let reg = registry();
    assert_eq!(reg.len(), 529);

    let mut by_mech: BTreeMap<Mechanism, usize> = BTreeMap::new();
    let mut by_class: BTreeMap<DomainClass, usize> = BTreeMap::new();
    let mut none_names = Vec::new();

    for name in all_names() {
        let m = mechanism_of(name);
        *by_mech.entry(m).or_insert(0) += 1;
        if m == Mechanism::Domain {
            let cls = domain_class_of(name).expect("domain pass must have DomainClass");
            *by_class.entry(cls).or_insert(0) += 1;
        }
        if m == Mechanism::None {
            none_names.push(name);
            assert!(implementation_for(name).is_none());
        } else {
            let imp = implementation_for(name).expect("implemented pass must have location");
            assert!(!imp.is_empty());
        }
    }

    assert_eq!(by_mech.get(&Mechanism::Frontend).copied(), Some(20));
    assert_eq!(by_mech.get(&Mechanism::Core).copied(), Some(14));
    assert_eq!(by_mech.get(&Mechanism::Domain).copied(), Some(452));
    assert_eq!(by_mech.get(&Mechanism::Backend).copied(), Some(41));
    assert_eq!(by_mech.get(&Mechanism::None).copied(), Some(2));

    none_names.sort_unstable();
    assert_eq!(none_names, vec!["nic-offload", "rdma-lower"]);

    assert_eq!(by_class.get(&DomainClass::Check).copied(), Some(242));
    assert_eq!(by_class.get(&DomainClass::Report).copied(), Some(90));
    assert_eq!(by_class.get(&DomainClass::Transform).copied(), Some(79));
    assert_eq!(by_class.get(&DomainClass::Artifact).copied(), Some(41));

    let all_tables = crate::domains::all_domain_tables();
    assert_eq!(all_tables.len(), 53);
    for tbl in all_tables {
        assert!(
            tbl.location.starts_with("crates/hi-domains/src/domains/")
                && tbl.location.contains(".rs::"),
            "non-canonical DomainTable::location: {}",
            tbl.location
        );
        let key = table_short_key(tbl);
        assert!(!key.is_empty());
        assert!(
            tables_for_keys(&[key])
                .iter()
                .any(|t| t.location == tbl.location),
            "tables_for_keys missing {key}"
        );
    }
    let md_doc = classification_md(pass_specs());
    assert!(
        !md_doc.contains("internal/"),
        "classification_md must not contain stale internal/ paths"
    );

    let emits = domain_emits();
    assert_eq!(emits.len(), 44);
    assert_eq!(emits.as_slice(), DOMAIN_EMITS);
    for &e in DOMAIN_EMITS {
        assert!(is_domain_emit(e), "DOMAIN_EMITS entry {e} not registered");
    }
}

#[test]
fn registry_order_follows_dependencies() {
    let reg = registry();
    let order = reg.order();
    assert_eq!(order.len(), 529);

    let mut pos = BTreeMap::new();
    for (i, &name) in order.iter().enumerate() {
        pos.insert(name, i);
    }

    for &name in order {
        let entry = reg.get(name).unwrap();
        for &dep in &entry.depends_on {
            assert!(
                pos[dep] < pos[name],
                "{name} runs before its dependency {dep}"
            );
        }
    }

    let front = frontend_names();
    for w in front.windows(2) {
        assert!(pos[w[0]] < pos[w[1]], "frontend {} before {}", w[1], w[0]);
    }
    for w in hi_core::MIDEND_PASSES.windows(2) {
        assert!(pos[w[0]] < pos[w[1]], "midend {} before {}", w[1], w[0]);
    }
    for name in all_names() {
        if mechanism_of(name) == Mechanism::Core && name != ERASURE_PASS {
            assert!(
                pos[name] < pos[ERASURE_PASS],
                "core pass {name} runs after {ERASURE_PASS}"
            );
        }
    }
    for name in backend_pass_names() {
        assert!(
            pos[name] > pos[ERASURE_PASS],
            "backend pass {name} runs before {ERASURE_PASS}"
        );
    }
    assert!(pos[ERASURE_PASS] > pos[*hi_core::MIDEND_PASSES.last().unwrap()]);
}

#[test]
fn plan_levels_match_specification() {
    let reg = registry();
    for opt in 0..=4 {
        let plan = plan_for(opt);
        assert_eq!(plan.steps.len(), 529);
        let enabled = reg.level_names(opt);
        for s in &plan.steps {
            let mech = mechanism_of(&s.name);
            let want = match mech {
                Mechanism::Frontend | Mechanism::Domain => true,
                Mechanism::Core => {
                    opt >= 1
                        || s.name == ERASURE_PASS
                        || midend_implementation(&s.name) == INPLACE_PASS
                }
                Mechanism::Backend => enabled.contains(&s.name),
                Mechanism::None => false,
            };
            assert_eq!(s.enabled, want, "opt {opt}: {} ({mech})", s.name);
            if !s.enabled {
                assert!(!s.reason.is_empty(), "disabled pass {} needs reason", s.name);
            }
        }
    }

    let at = |opt: usize, name: &str| reg.level_names(opt).iter().any(|s| s == name);
    assert!(!at(0, "superopt-block") && !at(2, "superopt-block") && at(3, "superopt-block"));
    assert!(!at(0, "licm") && at(1, "licm"));
    assert!(at(0, "inplace-update") && at(0, "fp2-inplace"));
    assert!(at(0, "no-alloc-verify") && !at(0, "proof-rewrite") && at(1, "proof-rewrite"));
}

const PROOF_MODULE: &str =
    "module example::proof where\n  theorem t : Int := 1\n  total fn run : Int = 1\n";

#[test]
fn erasure_certificate_and_tamper_detection() {
    let m = elaborate_src(PROOF_MODULE);
    let mut ctx = PassContext::new();
    let res = execute_pass(&mut ctx, ERASURE_PASS, &m).expect("execute check-erasure");
    assert_eq!(res.outcome.status, PassStatus::Transformed);
    assert_eq!(res.relation, Some(Relation::ProofErased));
    let cert = res.certificate.as_ref().expect("certificate");

    let after = hi_kernel::decode_module_data(&res.outcome.module.data).expect("decode");
    for d in &after.decls {
        assert!(d.proof.is_none(), "proof survived erasure in {}", d.name);
    }
    check_pass(
        ERASURE_PASS,
        Relation::ProofErased,
        &m,
        &res.outcome.module,
        &res.outcome.artifact,
        cert,
    )
    .expect("valid pass certificate");

    // Tampered output fails certificate check.
    let mut tampered_data = res.outcome.module.data.clone();
    let pos = tampered_data
        .windows(3)
        .position(|w| w == b"run")
        .expect("decl name in bytes");
    tampered_data[pos] = b'f';
    let tampered = Module::new(res.outcome.module.ir, tampered_data);
    assert!(
        check_pass(
            ERASURE_PASS,
            Relation::ProofErased,
            &m,
            &tampered,
            &res.outcome.artifact,
            cert
        )
        .is_err()
    );

    // Reissued certificate for corrupted bytes fails relation check.
    let corrupt_data = res.outcome.module.data[..res.outcome.module.data.len() - 1].to_vec();
    let corrupt = Module::new(res.outcome.module.ir, corrupt_data);
    let recert = certify_pass(
        ERASURE_PASS,
        Relation::ProofErased,
        &m,
        &corrupt,
        &res.outcome.artifact,
    );
    let err = check_pass(
        ERASURE_PASS,
        Relation::ProofErased,
        &m,
        &corrupt,
        &res.outcome.artifact,
        &recert,
    )
    .unwrap_err();
    assert!(err.to_string().contains("not the input with its proofs erased"));
}

#[test]
fn identity_certificate_rejects_changed_output() {
    let m = elaborate_src(PROOF_MODULE);
    let mut ctx = PassContext::new();
    let res = execute_pass(&mut ctx, "termination", &m).expect("termination");
    assert_eq!(res.outcome.status, PassStatus::Checked);
    assert_eq!(res.relation, Some(Relation::Identity));
    assert_eq!(res.outcome.module.data, m.data);
    let cert = res.certificate.as_ref().unwrap();

    check_pass(
        "termination",
        Relation::Identity,
        &m,
        &m,
        &res.outcome.artifact,
        cert,
    )
    .expect("valid identity cert");
    assert!(
        check_pass(
            "coverage",
            Relation::Identity,
            &m,
            &m,
            &res.outcome.artifact,
            cert
        )
        .is_err()
    );

    let mut changed_data = m.data.clone();
    changed_data.push(0);
    let changed = Module::new(m.ir, changed_data);
    let recert = certify_pass(
        "termination",
        Relation::Identity,
        &m,
        &changed,
        &res.outcome.artifact,
    );
    assert!(
        check_pass(
            "termination",
            Relation::Identity,
            &m,
            &changed,
            &res.outcome.artifact,
            &recert
        )
        .is_err()
    );
}

#[test]
fn unimplemented_backend_and_irrelevant_passes_decline() {
    let m = elaborate_src(PROOF_MODULE);
    let mut ctx = PassContext::new();

    assert_eq!(mechanism_of("cf-protect"), Mechanism::Backend);
    let res = execute_pass(&mut ctx, "cf-protect", &m).expect("cf-protect");
    assert_eq!(res.outcome.status, PassStatus::Declined);
    assert!(res.outcome.reason.contains("native backend"));
    assert!(res.certificate.is_none());

    for (name, why) in [
        ("rdma-lower", "vendor user-space provider"),
        ("nic-offload", "no supported target declares a NIC"),
    ] {
        let r = execute_pass(&mut ctx, name, &m).expect(name);
        assert_eq!(r.outcome.status, PassStatus::Declined);
        assert!(r.outcome.reason.contains(why), "{name}: {}", r.outcome.reason);
        assert!(r.certificate.is_none());
    }

    let r = execute_pass(&mut ctx, "dfg-extract", &m).expect("dfg-extract");
    assert_eq!(r.outcome.status, PassStatus::Declined);
    assert!(
        r.outcome.reason.contains("no @[cgra] kernel"),
        "got {}",
        r.outcome.reason
    );
}

#[test]
fn precondition_rejects_misaddressed_module() {
    let mut m = elaborate_src(PROOF_MODULE);
    m.hash = Hash([1u8; 32]);
    let mut ctx = PassContext::new();
    let err = execute_pass(&mut ctx, "termination", &m).unwrap_err();
    assert!(err.to_string().contains("precondition addressed"));
}

#[test]
fn parallel_midend_pipeline_is_deterministic_and_admitted() {
    let src = std::fs::read_to_string(repo_root().join("testdata/datatypes.hi")).expect("read");
    let m0 = elaborate_src(&src);

    let a = run_midend_pipeline(m0.clone(), 2).expect("pipeline run 1");
    let b = run_midend_pipeline(m0, 2).expect("pipeline run 2");

    assert_eq!(a.module.data, b.module.data, "pipeline output must be deterministic");
    assert_eq!(a.results.len(), b.results.len());
    for (ra, rb) in a.results.iter().zip(&b.results) {
        assert_eq!(ra.name, rb.name);
        assert_eq!(ra.outcome.status, rb.outcome.status);
        let ca = ra.certificate.as_ref().map(|c| c.content_hash());
        let cb = rb.certificate.as_ref().map(|c| c.content_hash());
        assert_eq!(ca, cb, "certificate mismatch for {}", ra.name);
    }
    hi_kernel::check(&a.module).expect("pipeline output must be kernel-admitted");
}

#[test]
fn sat_solver_basic_and_unsat() {
    let mut f = SatFormula::new();
    let a = f.new_var();
    let b = f.new_var();
    let c = f.new_var();
    f.add([a, b]);
    f.add([-a, c]);
    f.add([-b, -c]);
    let model = f.solve().expect("SAT");
    assert!(f.satisfies(&model));

    let mut u = SatFormula::new();
    let x = u.new_var();
    let y = u.new_var();
    u.add([x, y]);
    u.add([x, -y]);
    u.add([-x, y]);
    u.add([-x, -y]);
    assert!(u.solve().is_none());
}

fn parse_expect_header(first_line: &str) -> (Option<String>, Option<String>) {
    let code = first_line.find("kernel-code=").map(|i| {
        let rest = &first_line[i + "kernel-code=".len()..];
        rest.split_whitespace().next().unwrap_or("").to_string()
    });
    let msg = first_line.find("message=\"").map(|i| {
        let rest = &first_line[i + "message=\"".len()..];
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(next) = chars.next() {
                    out.push(next);
                }
            } else if c == '"' {
                break;
            } else {
                out.push(c);
            }
        }
        out
    });
    (code, msg)
}

/// Sweeps ALL 187 `E.PASS` reject fixtures in `testdata/reject/*.hi` through
/// the real `run_midend_pipeline(m, 2)`.
#[test]
fn all_187_epass_reject_fixtures_via_full_pipeline() {
    let dir = repo_root().join("testdata/reject");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read testdata/reject")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "hi"))
        .collect();
    entries.sort();

    let mut total_epass = 0usize;
    let mut rejected_exact = 0usize;
    let mut upstream_elab_failures: Vec<(String, String)> = Vec::new();
    let mut unexpected_passes: Vec<String> = Vec::new();
    let mut mismatched_errors: Vec<(String, String, String)> = Vec::new();

    for path in entries {
        let src = std::fs::read_to_string(&path).expect("read fixture");
        let first_line = src.lines().next().unwrap_or("");
        if !first_line.contains("E.PASS") {
            continue;
        }
        total_epass += 1;
        let fname = path.file_name().unwrap().to_string_lossy().into_owned();
        let (want_code, want_msg) = parse_expect_header(first_line);

        let m = match hi_core::elaborate(src.as_bytes(), Hash::bytes(src.as_bytes())) {
            Ok(m) => m,
            Err(e) => {
                upstream_elab_failures.push((fname, e.to_string()));
                continue;
            }
        };

        match run_midend_pipeline(m, 2) {
            Ok(_) => {
                unexpected_passes.push(fname);
            }
            Err(err) => {
                let err_str = err.to_string();
                let got_code = err.diagnostic().map(|d| d.code.as_str());
                let code_ok = match (&want_code, got_code) {
                    (Some(w), Some(g)) => w == g,
                    (Some(_), None) => false,
                    (None, _) => true,
                };
                let msg_ok = match &want_msg {
                    Some(w) => err_str.contains(w.as_str()),
                    None => true,
                };
                if code_ok && msg_ok {
                    rejected_exact += 1;
                } else {
                    mismatched_errors.push((
                        fname,
                        format!("want code={want_code:?} msg={want_msg:?}"),
                        format!("got code={got_code:?} err={err_str}"),
                    ));
                }
            }
        }
    }

    assert_eq!(total_epass, 187, "expected 187 E.PASS reject fixtures");
    eprintln!(
        "E.PASS reject fixture sweep: {rejected_exact}/{total_epass} exact match, {} upstream hi-core::elaborate failures, {} unexpected passes, {} mismatched errors",
        upstream_elab_failures.len(),
        unexpected_passes.len(),
        mismatched_errors.len()
    );
    for (f, e) in &upstream_elab_failures {
        eprintln!("  [upstream hi-core] {f}: {e}");
    }
    for f in &unexpected_passes {
        eprintln!("  [UNEXPECTED PASS] {f}");
    }
    for (f, w, g) in &mismatched_errors {
        eprintln!("  [MISMATCH] {f}: {w} | {g}");
    }

    assert!(
        upstream_elab_failures.is_empty(),
        "E.PASS fixtures failed upstream hi-core::elaborate: {upstream_elab_failures:?}"
    );
    assert!(
        unexpected_passes.is_empty(),
        "E.PASS fixtures unexpectedly passed pipeline: {unexpected_passes:?}"
    );
    assert!(
        mismatched_errors.is_empty(),
        "E.PASS fixtures rejected with wrong code/message: {mismatched_errors:?}"
    );
}

#[test]
fn positive_domain_fixtures_pass_full_pipeline() {
    let fixtures = [
        "testdata/polyhedral.hi",
        "testdata/quantum.hi",
        "testdata/zkfn.hi",
        "testdata/shader.hi",
        "testdata/dh.hi",
        "testdata/switch.hi",
        "testdata/fir.hi",
        "testdata/rt_edfvd.hi",
        "testdata/txn_snapshot.hi",
        "testdata/paxos.hi",
        "testdata/fact.hi",
        "testdata/datatypes.hi",
    ];

    for rel in fixtures {
        let path = repo_root().join(rel);
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let m = hi_core::elaborate(src.as_bytes(), Hash::bytes(src.as_bytes()))
            .unwrap_or_else(|e| panic!("elaborate {rel}: {e}"));
        let res = run_midend_pipeline(m.clone(), 2)
            .unwrap_or_else(|e| panic!("pipeline rejected positive fixture {rel}: {e}"));
        // Every pass certificate in the pipeline (including KernelReadmitted for
        // transforms and ProofErased for check-erasure) is verified, and the final
        // post-erasure CORE module decodes cleanly with zero surviving proof terms.
        let mut prev = m;
        for pr in &res.results {
            if let (Some(rel_kind), Some(cert)) = (pr.relation, &pr.certificate) {
                check_pass(
                    &pr.name,
                    rel_kind,
                    &prev,
                    &pr.outcome.module,
                    &pr.outcome.artifact,
                    cert,
                )
                .unwrap_or_else(|e| panic!("{rel} pass {} cert failed: {e}", pr.name));
            }
            prev = pr.outcome.module.clone();
        }
        let decoded = hi_kernel::decode_module_data(&res.module.data)
            .unwrap_or_else(|e| panic!("decode pipeline output for {rel}: {e}"));
        for d in &decoded.decls {
            assert!(
                d.proof.is_none(),
                "{rel}: proof term survived check-erasure in {}",
                d.name
            );
        }
    }
}

#[test]
fn nbe_normalize_benchmarks_stay_compact() {
    for rel in ["benchmarks/matmul.hi", "benchmarks/array_reduce.hi"] {
        let path = repo_root().join(rel);
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let m = hi_core::elaborate(src.as_bytes(), Hash::bytes(src.as_bytes()))
            .unwrap_or_else(|e| panic!("elaborate {rel}: {e}"));
        let t0 = std::time::Instant::now();
        let mut ctx = PassContext::new();
        let res = execute_pass(&mut ctx, "nbe-normalize", &m).expect("nbe-normalize");
        let elapsed = t0.elapsed();
        let json_bytes = serde_json::to_vec(&res.outcome.fields).expect("json");
        eprintln!(
            "[nbe-normalize] {rel}: json={} B, cbor={} B, elapsed={:?}",
            json_bytes.len(),
            res.outcome.artifact.len(),
            elapsed
        );
        assert!(
            json_bytes.len() < 16_384,
            "{rel}: nbe-normalize report too large ({} B)",
            json_bytes.len()
        );
        assert!(
            res.outcome.artifact.len() < 16_384,
            "{rel}: nbe-normalize CBOR artifact too large ({} B)",
            res.outcome.artifact.len()
        );
    }
}

fn cbor_uint_field(bytes: &[u8], key: &str) -> Option<u64> {
    let val = hi_hash::CborReader::new(bytes).read_value().ok()?;
    let hi_hash::CborValue::Map(entries) = val else {
        return None;
    };
    for (k, v) in entries {
        if let hi_hash::CborValue::Text(ks) = k
            && ks == key
            && let hi_hash::CborValue::Uint(n) = v
        {
            return Some(n);
        }
    }
    None
}

#[test]
fn split_frontend_passes_emit_decls_and_findings() {
    let src = std::fs::read_to_string(repo_root().join("testdata/effects_nontail.hi"))
        .expect("read effects_nontail.hi");
    let m = elaborate_src(&src);
    let mut ctx = PassContext::new();

    for pass in [
        "coverage",
        "flow",
        "termination",
        "grades",
        "linear",
        "capabilities",
        "sessions",
        "effects",
    ] {
        let res = execute_pass(&mut ctx, pass, &m)
            .unwrap_or_else(|e| panic!("frontend pass {pass} failed: {e}"));
        assert_eq!(res.outcome.status, PassStatus::Checked, "{pass}");
        assert!(
            cbor_uint_field(&res.outcome.artifact, "decls").is_some(),
            "{pass}: missing 'decls' in CBOR artifact"
        );
        assert!(
            cbor_uint_field(&res.outcome.artifact, "findings").is_some(),
            "{pass}: missing 'findings' in CBOR artifact"
        );
        assert!(
            cbor_uint_field(&res.outcome.artifact, "checked").is_none(),
            "{pass}: must not emit legacy collapsed 'checked' key"
        );
        if pass == "effects" {
            assert!(
                cbor_uint_field(&res.outcome.artifact, "findings").unwrap() >= 1,
                "effects pass should report performed effect findings"
            );
        }
    }
}

#[test]
fn repr_frontend_pass_propagates_invalid_repr_error() {
    let m = elaborate_src(PROOF_MODULE);
    let mut md = hi_kernel::decode_module_data(&m.data).expect("decode");
    md.decls.push(hi_kernel::ast::Decl {
        kind: "data".to_string(),
        name: "BadRepr".to_string(),
        attributes: vec!["repr(bogus_layout)".to_string()],
        ..hi_kernel::ast::Decl::default()
    });
    let bad_mod = Module::new(m.ir, hi_kernel::encode_module_data(&md));
    let mut ctx = PassContext::new();
    let err = execute_pass(&mut ctx, "repr", &bad_mod)
        .expect_err("repr pass must propagate repr_of error");
    assert!(
        err.to_string().contains("repr"),
        "unexpected repr error: {err}"
    );
}

#[test]
fn upgraded_wasmfx_emitter_lowers_clause_bodies_and_op_signatures() {
    // 1. Real non-tail clause body on testdata/effects_nontail.hi (no identity `(local.get $x)` stub)
    let src = std::fs::read_to_string(repo_root().join("testdata/effects_nontail.hi"))
        .expect("read effects_nontail.hi");
    let m = elaborate_src(&src);
    let md = hi_kernel::decode_module_data(&m.data).expect("decode");
    let view = DomainView::from_module(md);
    let wat = String::from_utf8(emit_domain("wasmfx", &view).expect("emit wasmfx")).expect("utf8");
    assert!(
        wat.contains("(tag $Count_bump (param i64) (result i64))")
            || wat.contains("(tag $bump (param i64) (result i64))"),
        "expected bump tag signature:\n{wat}"
    );
    assert!(
        wat.contains("(i64.add (resume $ct (local.get $x) (local.get $k)) (i64.const 1))"),
        "expected lowered counting/bump clause body in WAT:\n{wat}"
    );

    // 2. Derived non-i64 signature (`Bool -> Int`) and conditional + arithmetic clause body
    let typed_src = "module example::wasmfx_sig where\n  effect Flag { check : Bool -> Int }\n  handler flagger : Flag where\n    op check b => if b then (resume k 10) + 1 else 0\n  total fn prog : Int = perform check(true)\n  total fn main : Int = handle flagger with prog\n";
    let m2 = elaborate_src(typed_src);
    let md2 = hi_kernel::decode_module_data(&m2.data).expect("decode");
    let view2 = DomainView::from_module(md2);
    let wat2 =
        String::from_utf8(emit_domain("wasmfx", &view2).expect("emit wasmfx typed")).expect("utf8");
    assert!(
        wat2.contains("(tag $Flag_check (param i32) (result i64))")
            || wat2.contains("(tag $check (param i32) (result i64))"),
        "expected derived (param i32) (result i64) tag signature:\n{wat2}"
    );
    assert!(
        wat2.contains("(if (result i64)")
            && wat2.contains("(i64.add (resume $ct (i64.const 10) (local.get $k)) (i64.const 1))"),
        "expected lowered if + resume + add in clause WAT:\n{wat2}"
    );
}

#[test]
fn upgraded_unikernel_emitter_builds_freestanding_elf64() {
    let src = std::fs::read_to_string(repo_root().join("testdata/appliance.hi"))
        .expect("read appliance.hi");
    let m = elaborate_src(&src);
    let md = hi_kernel::decode_module_data(&m.data).expect("decode");
    let view = DomainView::from_module(md);
    let elf = emit_domain("unikernel", &view).expect("emit unikernel");
    assert!(elf.len() >= 64, "ELF too small");
    assert_eq!(&elf[0..4], b"\x7fELF", "must be ELF magic, not HILUNIK");
    assert_eq!(elf[4], 2, "must be ELFCLASS64");
    assert_eq!(
        u16::from_le_bytes(elf[16..18].try_into().unwrap()),
        2,
        "must be ET_EXEC"
    );
    assert_eq!(
        u16::from_le_bytes(elf[18..20].try_into().unwrap()),
        hi_codegen::EM_X86_64,
        "must be EM_X86_64"
    );
    assert!(
        elf.windows(b".note.hilang.manifest".len())
            .any(|w| w == b".note.hilang.manifest"),
        "missing .note.hilang.manifest section"
    );
    assert!(
        elf.windows(b".text".len()).any(|w| w == b".text"),
        "missing .text section"
    );
}

#[test]
fn upgraded_k_semantics_emitter_outputs_valid_k_module() {
    let src = std::fs::read_to_string(repo_root().join("testdata/semantics.hi"))
        .expect("read semantics.hi");
    let m = elaborate_src(&src);
    let md = hi_kernel::decode_module_data(&m.data).expect("decode");
    let view = DomainView::from_module(md);
    let k = String::from_utf8(emit_domain("k-semantics", &view).expect("emit k-semantics"))
        .expect("utf8");
    assert!(k.starts_with("module EXAMPLE-SEMANTICS\n"), "bad header:\n{k}");
    assert!(k.contains("imports INT\n"), "missing imports INT:\n{k}");
    assert!(k.contains("imports BOOL\n"), "missing imports BOOL:\n{k}");
    assert!(k.contains("syntax Int ::= double(Int) [function, total]"), "missing syntax:\n{k}");
    assert!(k.contains("rule double(N:Int) => (N +Int N)"), "missing K rule:\n{k}");
    assert!(k.contains("#if ") && k.contains(" #then ") && k.contains(" #else ") && k.contains(" #fi"), "expected K #if syntax:\n{k}");
    assert!(!k.contains("if x > 50 then"), "must not emit raw CORE Display:\n{k}");
    assert!(k.trim_end().ends_with("endmodule"), "missing endmodule:\n{k}");
}

#[test]
fn promoted_transform_passes_mutate_and_recertify_core() {
    let cases: &[(&str, &[&str])] = &[
        ("testdata/effects_nontail.hi", &["anf-convert", "cps-convert"]),
        ("testdata/pipeline.hi", &["closure-convert", "defunctionalize"]),
        ("testdata/reduce.hi", &["contract-boundary-insert", "blame-track"]),
        ("testdata/columns.hi", &["persistent-vector-lower"]),
        ("testdata/appliance.hi", &["unikernel-lower", "system-call-erase"]),
        ("testdata/services.hi", &["task-local-lower"]),
        ("testdata/qualified.hi", &["tier-place"]),
        ("testdata/kernels.hi", &["pim-place"]),
        ("testdata/quantized.hi", &["device-place", "reshard-lower", "recompute-place"]),
        ("testdata/cgra.hi", &["pe-place", "branch-dim-lower"]),
    ];

    for &(fixture, passes) in cases {
        let src = std::fs::read_to_string(repo_root().join(fixture))
            .unwrap_or_else(|e| panic!("read {fixture}: {e}"));
        let m = elaborate_src(&src);
        for &pass in passes {
            assert_eq!(
                domain_class_of(pass),
                Some(DomainClass::Transform),
                "{pass} must be DomainClass::Transform"
            );
            let mut ctx = PassContext::new();
            let res = execute_pass(&mut ctx, pass, &m)
                .unwrap_or_else(|e| panic!("{fixture}/{pass}: {e}"));
            assert_eq!(
                res.outcome.status,
                PassStatus::Transformed,
                "{fixture}/{pass} should transform CORE"
            );
            assert_eq!(res.relation, Some(Relation::KernelReadmitted));
            hi_kernel::check(&res.outcome.module)
                .unwrap_or_else(|e| panic!("{fixture}/{pass} kernel admission failed: {e}"));
        }
    }

    // cfi-instrument on a valid @[cfi] module annotates @[cf_protect] and recertifies.
    let cfi_src = "module example::cfi_t where\n  total fn f1 (x : Int) : Int = x + 1\n  total fn f2 (x : Int) : Int = x * 2\n  total fn apply (f : Int -> Int) (x : Int) : Int = f x\n  @[cfi]\n  total fn main (n : Int) : Int = apply f1 n + apply f2 n\n";
    let m_cfi = elaborate_src(cfi_src);
    let mut ctx = PassContext::new();
    let res = execute_pass(&mut ctx, "cfi-instrument", &m_cfi).expect("cfi-instrument");
    assert_eq!(res.outcome.status, PassStatus::Transformed);
    let after = hi_kernel::decode_module_data(&res.outcome.module.data).expect("decode");
    assert!(
        after
            .decls
            .iter()
            .any(|d| d.name == "main" && d.has_attr("cf_protect")),
        "cfi-instrument must annotate @[cf_protect] in CORE"
    );
    hi_kernel::check(&res.outcome.module).expect("cfi-instrument kernel admission");
}

#[test]
fn domain_view_caches_cgra_and_parallel_solvers() {
    // CGRA cache shared across all 8 CGRA passes + emitter
    let cgra_src = std::fs::read_to_string(repo_root().join("testdata/cgra.hi")).expect("read");
    let cgra_m = elaborate_src(&cgra_src);
    let cgra_view = DomainView::from_module(hi_kernel::decode_module_data(&cgra_m.data).unwrap());
    assert_eq!(cgra_view.cache_entries(), 0);
    let cgra_table = tables_for_keys(&["cgra"])[0];
    for spec in cgra_table.passes {
        assert!(
            (spec.run)(&cgra_view).unwrap().is_some(),
            "cgra pass {} failed",
            spec.name
        );
    }
    assert_eq!(
        cgra_view.cache_entries(),
        1,
        "all 8 CGRA passes must share 1 cached solver entry on DomainView"
    );

    // Parallel ML cache shared across all 8 std::parallel passes
    let par_src =
        std::fs::read_to_string(repo_root().join("testdata/quantized.hi")).expect("read");
    let par_m = elaborate_src(&par_src);
    let par_view = DomainView::from_module(hi_kernel::decode_module_data(&par_m.data).unwrap());
    assert_eq!(par_view.cache_entries(), 0);
    let quant_table = tables_for_keys(&["quant"])[0];
    for pass_name in [
        "stage-partition",
        "device-place",
        "microbatch-schedule",
        "comm-overlap",
        "reshard-lower",
        "recompute-place",
        "bubble-bound",
        "parallel-plan-verify",
    ] {
        let spec = quant_table
            .passes
            .iter()
            .find(|p| p.name == pass_name)
            .unwrap();
        assert!(
            (spec.run)(&par_view).unwrap().is_some(),
            "parallel pass {pass_name} failed"
        );
    }
    assert_eq!(
        par_view.cache_entries(),
        1,
        "all 8 parallel ML passes must share 1 cached solver entry on DomainView"
    );
}
