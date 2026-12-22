//! Comprehensive integration tests for `hi-query`:
//! - Canonical CBOR key digest & `evidence_key` (ported from `internal/query/query_test.go`)
//! - Cross-engine persistence & sorted/deduplicated evidence (ported from `query_test.go`)
//! - Store valid-object reuse, BLAKE2b-256 corruption detection & self-healing repair
//! - Multi-threaded `rayon` single-flight deduplication, error propagation & panic safety
//! - Automatic nested dependency tracking (computed + cache-hit children, `run_many`, `run_env`)
//! - Local (direct & indirect) and cross-thread mutual-recursion cycle rejection
//! - Deterministic `tool_id()` ELF `.note.gnu.build-id` parsing & `tool_store` cache paths

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, SystemTime};

use hi_hash::{CborEncoder, CborReader, CborValue, Hash};
use hi_query::{
    Context, Engine, Evidence, Key, QueryError, QueryHandler, QueryResult, Store, StoreError,
    evidence_key, parse_elf_gnu_build_id, tool_cache_dir_with, tool_id, tool_id_from_bytes,
    tool_id_from_executable, tool_key,
};
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// 1. Canonical CBOR Key Digest & Evidence Key
// ---------------------------------------------------------------------------

#[test]
fn query_key_canonical_cbor_and_evidence_key() {
    let kinds = [
        String::new(),
        "query".to_owned(),
        "q".repeat(24),
        "q".repeat(256),
    ];
    let versions = [0u64, 23, 24, 256, u64::MAX];

    for kind in &kinds {
        for n in [0usize, 1, 23, 24] {
            let inputs: Vec<Hash> = (0..n).map(|i| Hash::bytes(&[i as u8])).collect();
            for &version in &versions {
                let key = Key::new(kind.clone(), inputs.clone(), version);

                // Must match dynamic CborValue canonical map encoding (RFC 8949 §4.2.1).
                let map_val = CborValue::Map(vec![
                    (
                        CborValue::Text("Inputs".into()),
                        CborValue::Array(
                            inputs
                                .iter()
                                .map(|h| CborValue::Bytes(h.as_bytes().to_vec()))
                                .collect(),
                        ),
                    ),
                    (
                        CborValue::Text("Kind".into()),
                        CborValue::Text(kind.clone()),
                    ),
                    (CborValue::Text("Version".into()), CborValue::Uint(version)),
                ]);
                let expected = Hash::from_cbor_value(&map_val);
                let actual = key.digest();
                assert_eq!(
                    actual,
                    expected,
                    "kind len={}, inputs={}, version={version}",
                    kind.len(),
                    n
                );

                // Encoded wire bytes must satisfy strict canonical CBOR decoding.
                let mut enc = CborEncoder::new();
                key.encode_cbor(&mut enc);
                let mut reader = CborReader::new(enc.as_slice());
                let decoded = reader
                    .read_value()
                    .expect("key CBOR must be strictly canonical");
                reader.finish().expect("no trailing bytes");
                assert_eq!(Hash::from_cbor_value(&decoded), actual);

                // Evidence key must match canonical CBOR `["evidence", qh]`.
                let expected_ev = Hash::from_cbor_value(&CborValue::Array(vec![
                    CborValue::Text("evidence".into()),
                    CborValue::Bytes(actual.as_bytes().to_vec()),
                ]));
                assert_eq!(evidence_key(actual), expected_ev);
            }
        }
    }

    // Distinct fields produce distinct digests.
    let h0 = Hash::bytes(b"a");
    let h1 = Hash::bytes(b"b");
    let k_base = Key::new("parse", vec![h0], 1);
    assert_ne!(k_base.digest(), Key::new("check", vec![h0], 1).digest());
    assert_ne!(k_base.digest(), Key::new("parse", vec![h1], 1).digest());
    assert_ne!(k_base.digest(), Key::new("parse", vec![h0], 2).digest());
    assert_ne!(k_base.digest(), Key::new("parse", vec![h0, h1], 1).digest());
}

// ---------------------------------------------------------------------------
// 2. Persistence Across Engines (Port of TestEnginePersistsAcrossEngines)
// ---------------------------------------------------------------------------

#[test]
fn engine_persists_across_engines_with_sorted_deduped_deps() {
    let dir = tempfile::tempdir().expect("tempdir");
    let calls = Arc::new(AtomicUsize::new(0));

    let run_once = || -> (QueryResult, Engine, Vec<Hash>) {
        let store = Arc::new(Store::open(dir.path()).expect("open store"));
        let first_in = store.put(b"ab").expect("put");
        let mut inputs = vec![first_in];
        for i in 0u8..6 {
            inputs.push(store.put(&[i]).expect("put"));
        }
        let mut want_deps = inputs.clone();
        want_deps.sort_unstable();
        want_deps.dedup();

        // Append duplicate inputs to verify deduplication beyond the inline cap of 4.
        let last = *inputs.last().unwrap();
        inputs.push(last);
        inputs.push(first_in);

        let engine = Engine::new(store);
        let calls_ref = Arc::clone(&calls);
        engine.register("double", move |ctx, k| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            let head = ctx.read(k.inputs[0])?;
            for &h in &k.inputs[1..] {
                let _ = ctx.read(h)?;
            }
            let mut out = Vec::with_capacity(head.len() * 2);
            out.extend_from_slice(&head);
            out.extend_from_slice(&head);
            Ok(out)
        });

        let res = engine
            .run(&Key::new("double", inputs, 1))
            .expect("query double");
        (res, engine, want_deps)
    };

    let (first, e1, want_deps) = run_once();
    let (second, e2, _) = run_once();

    assert_eq!(first.value, b"abab");
    assert_eq!(second.value, b"abab");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(e1.computed(), 1);
    assert_eq!(e2.computed(), 0);
    assert_eq!(first.evidence.hash, Hash::bytes(b"abab"));
    assert_eq!(first.evidence, second.evidence);
    assert_eq!(first.evidence.deps, want_deps);
}

// ---------------------------------------------------------------------------
// 3. Store Reuse, BLAKE2b-256 Corruption Detection & Self-Healing Repair
// ---------------------------------------------------------------------------

#[test]
fn store_reuses_valid_objects_and_repairs_corruption() {
    let dir = tempfile::tempdir().expect("tempdir");
    let contents = b"correct";

    let s1 = Store::open(dir.path()).expect("open");
    let h = s1.put(contents).expect("put");
    let obj_path = dir.path().join("objects").join(h.to_hex());

    // Backdate mtime to detect needless rewrites.
    let stamp = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
    fs::File::options()
        .write(true)
        .open(&obj_path)
        .expect("open obj")
        .set_modified(stamp)
        .expect("set mtime");

    let s2 = Store::open(dir.path()).expect("open");
    assert_eq!(s2.put(contents).expect("put existing"), h);
    let mtime = fs::metadata(&obj_path).expect("stat").modified().expect("mtime");
    assert_eq!(mtime, stamp, "put rewrote an already-valid cache object");

    // Corrupt object on disk with same-length wrong bytes.
    let corrupt = b"corrupt";
    assert_eq!(corrupt.len(), contents.len());
    fs::write(&obj_path, corrupt).expect("corrupt file");

    // Fresh store must reject the corrupted blob on read.
    let s3 = Store::open(dir.path()).expect("open");
    assert!(s3.get(h).is_none());
    assert!(!s3.has(h));
    match s3.get_checked(h) {
        Err(StoreError::CorruptObject { expected, actual }) => {
            assert_eq!(expected, h);
            assert_eq!(actual, Hash::bytes(corrupt));
        }
        other => panic!("expected CorruptObject, got {other:?}"),
    }

    // Putting valid bytes again repairs the corrupt object atomically.
    let s4 = Store::open(dir.path()).expect("open");
    assert_eq!(s4.put(contents).expect("repair"), h);

    let s5 = Store::open(dir.path()).expect("open");
    assert_eq!(s5.get(h).as_deref(), Some(contents.as_slice()));
}

#[test]
fn engine_heals_corrupted_value_and_evidence_blobs_on_disk() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dep_blob = {
        let s = Store::open(dir.path()).expect("open");
        s.put(b"input-payload").expect("put")
    };
    let key = Key::new("transform", vec![dep_blob], 1);
    let qh = key.digest();

    let make_engine = || {
        let store = Arc::new(Store::open(dir.path()).expect("open"));
        let engine = Engine::new(store);
        engine.register("transform", |ctx, k| {
            let mut b = ctx.read(k.inputs[0])?.to_vec();
            b.reverse();
            Ok(b)
        });
        engine
    };

    // Initial computation.
    let e1 = make_engine();
    let r1 = e1.run(&key).expect("run 1");
    assert_eq!(e1.computed(), 1);
    assert_eq!(r1.evidence.deps, vec![dep_blob]);

    // Corrupt value blob on disk -> Engine 2 detects corruption, recomputes & heals.
    let val_path = dir.path().join("objects").join(r1.evidence.hash.to_hex());
    fs::write(&val_path, b"corrupted-val").expect("corrupt value");

    let e2 = make_engine();
    let r2 = e2.run(&key).expect("run 2");
    assert_eq!(e2.computed(), 1);
    assert_eq!(r2, r1);

    // Engine 3 hits healed disk cache cleanly.
    let e3 = make_engine();
    let r3 = e3.run(&key).expect("run 3");
    assert_eq!(e3.computed(), 0);
    assert_eq!(r3, r1);

    // Corrupt evidence blob on disk -> Engine 4 detects corruption, recomputes & heals.
    let ev_ref = e3
        .store()
        .get_ref(evidence_key(qh))
        .expect("evidence ref exists");
    let ev_path = dir.path().join("objects").join(ev_ref.to_hex());
    fs::write(&ev_path, b"bad-evidence-bytes").expect("corrupt evidence");

    let e4 = make_engine();
    let r4 = e4.run(&key).expect("run 4");
    assert_eq!(e4.computed(), 1);
    assert_eq!(r4, r1);

    let e5 = make_engine();
    let r5 = e5.run(&key).expect("run 5");
    assert_eq!(e5.computed(), 0);
    assert_eq!(r5, r1);
}

#[test]
fn store_rejects_corrupted_ref_and_non_regular_object() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = Store::open(dir.path()).expect("open");

    let bad_ref_key = Hash::bytes(b"bad-ref");
    fs::write(
        dir.path().join("refs").join(bad_ref_key.to_hex()),
        b"not-a-valid-64-char-hex",
    )
    .expect("write bad ref");
    assert!(store.get_ref(bad_ref_key).is_none());
    assert!(matches!(
        store.get_ref_checked(bad_ref_key),
        Err(StoreError::CorruptRef { key }) if key == bad_ref_key
    ));

    let dir_obj_hash = Hash::bytes(b"dir-object");
    fs::create_dir(dir.path().join("objects").join(dir_obj_hash.to_hex())).expect("mkdir");
    assert!(store.get(dir_obj_hash).is_none());
    assert!(matches!(
        store.get_checked(dir_obj_hash),
        Err(StoreError::NonRegularObject { hash }) if hash == dir_obj_hash
    ));
}

#[test]
fn store_concurrent_disk_writes_leave_no_temp_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = Arc::new(Store::open(dir.path()).expect("open"));

    let hashes: Vec<Hash> = (0u32..128)
        .into_par_iter()
        .map(|i| {
            let payload = format!("blob-payload-{}", i % 32);
            let h = store.put(payload.as_bytes()).expect("put");
            let rk = Hash::bytes(&i.to_le_bytes());
            store.set_ref(rk, h).expect("set_ref");
            h
        })
        .collect();

    // Verify all blobs and refs from a brand-new Store instance.
    let fresh = Store::open(dir.path()).expect("reopen");
    for (i, h) in hashes.into_iter().enumerate() {
        let expected = format!("blob-payload-{}", i % 32);
        assert_eq!(fresh.get(h).as_deref(), Some(expected.as_bytes()));
        let rk = Hash::bytes(&(i as u32).to_le_bytes());
        assert_eq!(fresh.get_ref(rk), Some(h));
    }

    // No `.tmp-*` files leaked in `objects` or `refs`.
    for sub in ["objects", "refs"] {
        for entry in fs::read_dir(dir.path().join(sub)).expect("readdir") {
            let name = entry.expect("entry").file_name();
            let name = name.to_string_lossy();
            assert!(!name.starts_with(".tmp-"), "leaked temp file {name}");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Multi-Threaded Rayon Single-Flight Contention Tests
// ---------------------------------------------------------------------------

#[test]
fn single_flight_deduplicates_contended_rayon_workers() {
    let store = Arc::new(Store::in_memory());
    let engine = Arc::new(Engine::new(store));
    let calls = Arc::new(AtomicUsize::new(0));

    let calls_ref = Arc::clone(&calls);
    engine.register("expensive", move |_ctx, key| {
        calls_ref.fetch_add(1, Ordering::SeqCst);
        // Hold leadership briefly so all parallel rayon workers genuinely contend on the Condvar.
        thread::sleep(Duration::from_millis(40));
        Ok(format!("computed:{}:{}", key.kind, key.version).into_bytes())
    });

    let key = Key::new("expensive", vec![Hash::bytes(b"seed")], 7);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .expect("rayon pool");

    let results: Vec<QueryResult> = pool.install(|| {
        (0..64)
            .into_par_iter()
            .map(|_| engine.run(&key).expect("run"))
            .collect()
    });

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(engine.computed(), 1);
    let expected = b"computed:expensive:7";
    for res in results {
        assert_eq!(res.value, expected);
        assert_eq!(res.evidence.hash, Hash::bytes(expected));
    }
}

#[test]
fn single_flight_propagates_error_to_followers_and_allows_retry() {
    let engine = Arc::new(Engine::new(Arc::new(Store::in_memory())));
    let attempts = Arc::new(AtomicUsize::new(0));
    let start_barrier = Arc::new(Barrier::new(6));

    let attempts_ref = Arc::clone(&attempts);
    engine.register("flaky", move |_ctx, key| {
        let n = attempts_ref.fetch_add(1, Ordering::SeqCst);
        // Hold leadership briefly so all 5 peer threads contend on the same flight.
        thread::sleep(Duration::from_millis(30));
        if n == 0 {
            Err(QueryError::handler(&key.kind, "transient failure"))
        } else {
            Ok(b"recovered".to_vec())
        }
    });

    let key = Key::new("flaky", vec![], 1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(6)
        .build()
        .expect("rayon pool");

    let first_wave: Vec<std::result::Result<QueryResult, QueryError>> = pool.install(|| {
        (0..6)
            .into_par_iter()
            .map(|_| {
                start_barrier.wait();
                engine.run(&key)
            })
            .collect()
    });

    assert_eq!(attempts.load(Ordering::SeqCst), 1);
    assert_eq!(engine.computed(), 0);
    for res in first_wave {
        assert!(matches!(res, Err(QueryError::HandlerFailed { .. })));
    }

    // Retry after failed flight must succeed and memoize.
    let ok = engine.run(&key).expect("retry succeeds");
    assert_eq!(ok.value, b"recovered");
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(engine.computed(), 1);
}

#[test]
fn single_flight_leader_panic_wakes_followers_without_deadlock() {
    let engine = Arc::new(Engine::new(Arc::new(Store::in_memory())));
    let started = Arc::new(Barrier::new(2));

    let started_ref = Arc::clone(&started);
    engine.register("panicker", move |_ctx, _key| {
        started_ref.wait();
        // Give followers a moment to enter `wait_for_flight`.
        thread::sleep(Duration::from_millis(25));
        panic!("boom inside handler");
    });

    let key = Key::new("panicker", vec![], 1);

    let e_leader = Arc::clone(&engine);
    let k_leader = key.clone();
    let leader = thread::spawn(move || e_leader.run(&k_leader));

    // Wait until leader has entered the handler and holds the flight.
    started.wait();

    let mut followers = Vec::new();
    for _ in 0..4 {
        let e = Arc::clone(&engine);
        let k = key.clone();
        followers.push(thread::spawn(move || e.run(&k)));
    }

    assert!(leader.join().is_err(), "leader thread should panic");
    for f in followers {
        let res = f.join().expect("follower must not panic or deadlock");
        assert!(
            matches!(res, Err(QueryError::HandlerPanicked { ref kind }) if kind == "panicker"),
            "expected HandlerPanicked, got {res:?}"
        );
    }
    assert_eq!(engine.computed(), 0);
}

// ---------------------------------------------------------------------------
// 5. Automatic Nested Dependency Tracking & Evidence Recording
// ---------------------------------------------------------------------------

#[test]
fn nested_queries_record_child_hashes_in_parent_evidence() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = Arc::new(Store::open(dir.path()).expect("open"));
    let b1 = store.put(b"blob-1").expect("put");
    let b2 = store.put(b"blob-2").expect("put");
    let b_leaf = store.put(b"leaf-data").expect("put");

    let engine = Engine::new(Arc::clone(&store));

    let leaf_key = Key::new("leaf", vec![b_leaf], 1);
    let mid_a_key = Key::new("mid_a", vec![b1, b_leaf], 1);
    let mid_b_key = Key::new("mid_b", vec![b2, b_leaf], 1);
    let root_key = Key::new("root", vec![b1, b2, b_leaf], 1);

    engine.register("leaf", |ctx, k| Ok(ctx.read(k.inputs[0])?.to_vec()));

    let leaf_for_a = leaf_key.clone();
    engine.register("mid_a", move |ctx, k| {
        let mut out = ctx.read(k.inputs[0])?.to_vec();
        let leaf = ctx.run(&leaf_for_a)?;
        out.extend_from_slice(&leaf.value);
        Ok(out)
    });

    let leaf_for_b = leaf_key.clone();
    engine.register("mid_b", move |ctx, k| {
        let mut out = ctx.read(k.inputs[0])?.to_vec();
        // `leaf` is already cached in memory here, yet `mid_b` MUST still record it!
        let leaf = ctx.run(&leaf_for_b)?;
        out.extend_from_slice(&leaf.value);
        Ok(out)
    });

    let a_for_root = mid_a_key.clone();
    let b_for_root = mid_b_key.clone();
    engine.register("root", move |ctx, _k| {
        let ra = ctx.run(&a_for_root)?;
        let rb = ctx.run(&b_for_root)?;
        let mut out = ra.value;
        out.push(b'|');
        out.extend_from_slice(&rb.value);
        Ok(out)
    });

    let root_res = engine.run(&root_key).expect("root");
    assert_eq!(root_res.value, b"blob-1leaf-data|blob-2leaf-data");
    assert_eq!(engine.computed(), 4);

    let mut want_root_deps = vec![mid_a_key.digest(), mid_b_key.digest()];
    want_root_deps.sort_unstable();
    assert_eq!(root_res.evidence.deps, want_root_deps);

    let mid_a_res = engine.run(&mid_a_key).expect("mid_a cached");
    let mut want_a_deps = vec![b1, leaf_key.digest()];
    want_a_deps.sort_unstable();
    assert_eq!(mid_a_res.evidence.deps, want_a_deps);

    let mid_b_res = engine.run(&mid_b_key).expect("mid_b cached");
    let mut want_b_deps = vec![b2, leaf_key.digest()];
    want_b_deps.sort_unstable();
    assert_eq!(mid_b_res.evidence.deps, want_b_deps);

    // Reload from disk in a brand-new engine: evidence matches exactly.
    let fresh_engine = Engine::new(Arc::new(Store::open(dir.path()).expect("reopen")));
    fresh_engine.register("root", |_ctx, _k| unreachable!("should load from disk"));
    let reloaded = fresh_engine.run(&root_key).expect("reload root");
    assert_eq!(fresh_engine.computed(), 0);
    assert_eq!(reloaded, root_res);
}

#[test]
fn run_many_deduplicates_and_records_parent_deps() {
    let engine = Engine::new(Arc::new(Store::in_memory()));
    let calls = Arc::new(AtomicUsize::new(0));

    let calls_ref = Arc::clone(&calls);
    engine.register("item", move |_ctx, k| {
        calls_ref.fetch_add(1, Ordering::SeqCst);
        Ok(k.version.to_le_bytes().to_vec())
    });

    engine.register("batch", |ctx, _k| {
        let keys = vec![
            Key::new("item", vec![], 1),
            Key::new("item", vec![], 2),
            Key::new("item", vec![], 1),
            Key::new("item", vec![], 3),
            Key::new("item", vec![], 2),
        ];
        let results = ctx.engine().run_many(&keys)?;
        let mut out = Vec::new();
        for r in results {
            out.extend_from_slice(&r.value);
        }
        Ok(out)
    });

    let res = engine.run(&Key::new("batch", vec![], 1)).expect("batch");
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(engine.computed(), 4);

    let mut want = vec![
        Key::new("item", vec![], 1).digest(),
        Key::new("item", vec![], 2).digest(),
        Key::new("item", vec![], 3).digest(),
    ];
    want.sort_unstable();
    assert_eq!(res.evidence.deps, want);
}

#[test]
fn run_env_provides_typed_downcast_context() {
    struct CompilerEnv {
        prefix: String,
    }

    let engine = Engine::new(Arc::new(Store::in_memory()));
    engine.register("greet", |ctx, _k| {
        assert!(ctx.env::<u32>().is_none());
        let env = ctx
            .env::<CompilerEnv>()
            .ok_or_else(|| QueryError::handler("greet", "missing CompilerEnv"))?;
        Ok(format!("{}:world", env.prefix).into_bytes())
    });

    let env = CompilerEnv {
        prefix: "hello".to_owned(),
    };
    let res = engine
        .run_env(&Key::new("greet", vec![], 1), &env)
        .expect("run_env");
    assert_eq!(res.value, b"hello:world");
}

// ---------------------------------------------------------------------------
// 6. Cycle Rejection (Direct, Indirect & Cross-Thread)
// ---------------------------------------------------------------------------

#[test]
fn rejects_direct_self_recursive_cycle() {
    let engine = Engine::new(Arc::new(Store::in_memory()));
    engine.register("self_loop", |ctx, k| {
        let _ = ctx.run(k)?;
        Ok(vec![])
    });
    engine.register("ok", |_ctx, _k| Ok(b"fine".to_vec()));

    let key = Key::new("self_loop", vec![], 1);
    let qh = key.digest();
    let err = engine.run(&key).expect_err("must detect self cycle");
    match err {
        QueryError::CycleDetected {
            kind,
            digest,
            chain,
        } => {
            assert_eq!(kind, "self_loop");
            assert_eq!(digest, qh);
            assert_eq!(chain, vec![qh, qh]);
        }
        other => panic!("expected CycleDetected, got {other:?}"),
    }
    assert_eq!(engine.computed(), 0);

    // Engine remains completely usable after rejecting a cycle.
    let res = engine.run(&Key::new("ok", vec![], 1)).expect("ok query");
    assert_eq!(res.value, b"fine");
    assert_eq!(engine.computed(), 1);
}

#[test]
fn rejects_indirect_mutual_recursion_cycle() {
    let engine = Engine::new(Arc::new(Store::in_memory()));
    let ka = Key::new("a", vec![], 1);
    let kb = Key::new("b", vec![], 1);
    let kc = Key::new("c", vec![], 1);

    let kb_clone = kb.clone();
    engine.register("a", move |ctx, _| Ok(ctx.run(&kb_clone)?.value));
    let kc_clone = kc.clone();
    engine.register("b", move |ctx, _| Ok(ctx.run(&kc_clone)?.value));
    let ka_clone = ka.clone();
    engine.register("c", move |ctx, _| Ok(ctx.run(&ka_clone)?.value));

    let err = engine.run(&ka).expect_err("must detect indirect cycle");
    match err {
        QueryError::CycleDetected {
            kind,
            digest,
            chain,
        } => {
            assert_eq!(kind, "a");
            assert_eq!(digest, ka.digest());
            assert_eq!(chain, vec![ka.digest(), kb.digest(), kc.digest(), ka.digest()]);
        }
        other => panic!("expected CycleDetected, got {other:?}"),
    }
    assert_eq!(engine.computed(), 0);
}

#[test]
fn rejects_cross_thread_mutual_recursion_cycle_without_deadlock() {
    let engine = Arc::new(Engine::new(Arc::new(Store::in_memory())));
    let sync_start = Arc::new(Barrier::new(2));

    let ka = Key::new("a", vec![], 1);
    let kb = Key::new("b", vec![], 1);

    let b1 = Arc::clone(&sync_start);
    let kb_for_a = kb.clone();
    engine.register("a", move |ctx, _| {
        b1.wait();
        Ok(ctx.run(&kb_for_a)?.value)
    });

    let b2 = Arc::clone(&sync_start);
    let ka_for_b = ka.clone();
    engine.register("b", move |ctx, _| {
        b2.wait();
        Ok(ctx.run(&ka_for_b)?.value)
    });

    let e1 = Arc::clone(&engine);
    let e2 = Arc::clone(&engine);
    let t1 = thread::spawn(move || e1.run(&ka));
    let t2 = thread::spawn(move || e2.run(&kb));

    let r1 = t1.join().expect("t1 joined");
    let r2 = t2.join().expect("t2 joined");
    assert!(matches!(r1, Err(QueryError::CycleDetected { .. })), "r1={r1:?}");
    assert!(matches!(r2, Err(QueryError::CycleDetected { .. })), "r2={r2:?}");
    assert_eq!(engine.computed(), 0);
}

// ---------------------------------------------------------------------------
// 7. Unknown Kind, Missing Blob & Duplicate Registration
// ---------------------------------------------------------------------------

#[test]
fn unknown_kind_and_missing_blob_return_typed_errors() {
    let engine = Engine::new(Arc::new(Store::in_memory()));
    assert!(!engine.has_handler("missing"));
    assert!(matches!(
        engine.run(&Key::new("missing", vec![], 1)),
        Err(QueryError::UnknownKind { kind }) if kind == "missing"
    ));

    engine.register("reader", |ctx, k| Ok(ctx.read(k.inputs[0])?.to_vec()));
    assert!(engine.has_handler("reader"));
    let absent = Hash::bytes(b"never-stored");
    assert!(matches!(
        engine.run(&Key::new("reader", vec![absent], 1)),
        Err(QueryError::MissingBlob { hash }) if hash == absent
    ));
}

#[test]
#[should_panic(expected = "duplicate registration")]
fn duplicate_registration_panics() {
    let engine = Engine::new(Arc::new(Store::in_memory()));
    engine.register("dup", |_ctx, _k| Ok(vec![]));
    engine.register("dup", |_ctx, _k| Ok(vec![]));
}

// ---------------------------------------------------------------------------
// 8. `tool_id()`, ELF `.note.gnu.build-id` Parsing & `tool_store()` Paths
// ---------------------------------------------------------------------------

/// Builds a minimal valid ELF binary containing a GNU build-id note.
fn build_synthetic_elf(
    is_64: bool,
    little_endian: bool,
    build_id: &[u8],
    use_sections: bool,
) -> Vec<u8> {
    let put_u16 = |buf: &mut [u8], v: u16| {
        buf.copy_from_slice(&if little_endian {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        });
    };
    let put_u32 = |buf: &mut [u8], v: u32| {
        buf.copy_from_slice(&if little_endian {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        });
    };
    let put_u64 = |buf: &mut [u8], v: u64| {
        buf.copy_from_slice(&if little_endian {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        });
    };

    // Build ELF note payload: namesz=4, descsz=len, type=3 (NT_GNU_BUILD_ID), "GNU\0", desc.
    let mut note = Vec::new();
    let mut hdr = [0u8; 12];
    put_u32(&mut hdr[0..4], 4);
    put_u32(&mut hdr[4..8], build_id.len() as u32);
    put_u32(&mut hdr[8..12], 3);
    note.extend_from_slice(&hdr);
    note.extend_from_slice(b"GNU\0");
    note.extend_from_slice(build_id);
    while !note.len().is_multiple_of(4) {
        note.push(0);
    }

    let ehdr_len = if is_64 { 64usize } else { 52usize };
    let mut elf = vec![0u8; ehdr_len];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = if is_64 { 2 } else { 1 };
    elf[5] = if little_endian { 1 } else { 2 };
    elf[6] = 1; // EV_CURRENT

    if use_sections {
        // Layout: [Ehdr] [note] [shstrtab] [3 section headers: null, .note.gnu.build-id, .shstrtab]
        let note_off = elf.len();
        elf.extend_from_slice(&note);

        let shstrtab_off = elf.len();
        let shstrtab = b"\0.note.gnu.build-id\0.shstrtab\0";
        elf.extend_from_slice(shstrtab);
        while !elf.len().is_multiple_of(8) {
            elf.push(0);
        }

        let shoff = elf.len();
        let shentsize = if is_64 { 64usize } else { 40usize };
        let mut sh = vec![0u8; 3 * shentsize];

        // Section 1: .note.gnu.build-id (SHT_NOTE = 7, name offset = 1)
        let s1 = &mut sh[shentsize..2 * shentsize];
        put_u32(&mut s1[0..4], 1);
        put_u32(&mut s1[4..8], 7);
        if is_64 {
            put_u64(&mut s1[24..32], note_off as u64);
            put_u64(&mut s1[32..40], note.len() as u64);
        } else {
            put_u32(&mut s1[16..20], note_off as u32);
            put_u32(&mut s1[20..24], note.len() as u32);
        }

        // Section 2: .shstrtab (SHT_STRTAB = 3, name offset = 20)
        let s2 = &mut sh[2 * shentsize..3 * shentsize];
        put_u32(&mut s2[0..4], 20);
        put_u32(&mut s2[4..8], 3);
        if is_64 {
            put_u64(&mut s2[24..32], shstrtab_off as u64);
            put_u64(&mut s2[32..40], shstrtab.len() as u64);
        } else {
            put_u32(&mut s2[16..20], shstrtab_off as u32);
            put_u32(&mut s2[20..24], shstrtab.len() as u32);
        }

        elf.extend_from_slice(&sh);

        if is_64 {
            put_u64(&mut elf[40..48], shoff as u64);
            put_u16(&mut elf[58..60], shentsize as u16);
            put_u16(&mut elf[60..62], 3);
            put_u16(&mut elf[62..64], 2);
        } else {
            put_u32(&mut elf[32..36], shoff as u32);
            put_u16(&mut elf[46..48], shentsize as u16);
            put_u16(&mut elf[48..50], 3);
            put_u16(&mut elf[50..52], 2);
        }
    } else {
        // Stripped binary: no section headers, only PT_NOTE (p_type = 4) program header.
        let phentsize = if is_64 { 56usize } else { 32usize };
        let phoff = elf.len();
        let note_off = phoff + phentsize;

        let mut ph = vec![0u8; phentsize];
        put_u32(&mut ph[0..4], 4); // PT_NOTE
        if is_64 {
            put_u64(&mut ph[8..16], note_off as u64);
            put_u64(&mut ph[32..40], note.len() as u64);
            put_u64(&mut elf[32..40], phoff as u64);
            put_u16(&mut elf[54..56], phentsize as u16);
            put_u16(&mut elf[56..58], 1);
        } else {
            put_u32(&mut ph[4..8], note_off as u32);
            put_u32(&mut ph[16..20], note.len() as u32);
            put_u32(&mut elf[28..32], phoff as u32);
            put_u16(&mut elf[42..44], phentsize as u16);
            put_u16(&mut elf[44..46], 1);
        }

        elf.extend_from_slice(&ph);
        elf.extend_from_slice(&note);
    }

    elf
}

#[test]
fn parse_elf_gnu_build_id_supports_elf64_elf32_le_be_and_stripped_pt_note() {
    let want: Vec<u8> = (0u8..20).collect();

    for (is_64, le, use_sections) in [
        (true, true, true),
        (true, false, true),
        (false, true, true),
        (false, false, true),
        (true, true, false),
        (false, false, false),
    ] {
        let elf = build_synthetic_elf(is_64, le, &want, use_sections);
        let got = parse_elf_gnu_build_id(&elf);
        assert_eq!(
            got.as_deref(),
            Some(want.as_slice()),
            "failed for is_64={is_64} le={le} use_sections={use_sections}"
        );
    }

    // Same build-id yields identical tool_id; different build-id yields different tool_id.
    let elf_a = build_synthetic_elf(true, true, b"build-id-alpha-12345", true);
    let elf_a_stripped = build_synthetic_elf(true, true, b"build-id-alpha-12345", false);
    let elf_b = build_synthetic_elf(true, true, b"build-id-beta--12345", true);
    assert_eq!(
        tool_id_from_bytes(&elf_a),
        tool_id_from_bytes(&elf_a_stripped)
    );
    assert_ne!(tool_id_from_bytes(&elf_a), tool_id_from_bytes(&elf_b));

    // Non-ELF binary falls back deterministically to executable BLAKE2b-256 digest.
    let raw1 = b"not-an-elf-binary-v1";
    let raw2 = b"not-an-elf-binary-v2";
    assert!(parse_elf_gnu_build_id(raw1).is_none());
    assert_eq!(tool_id_from_bytes(raw1), tool_id_from_bytes(raw1));
    assert_ne!(tool_id_from_bytes(raw1), tool_id_from_bytes(raw2));
}

#[test]
fn tool_id_and_cache_dir_resolution_work_for_running_binary() {
    let id1 = tool_id();
    let id2 = tool_id();
    assert_eq!(id1, id2);
    assert!(!id1.is_zero());

    let exe = std::env::current_exe().expect("current_exe");
    assert_eq!(tool_id_from_executable(&exe).expect("from exe"), id1);

    // XDG_CACHE_HOME takes precedence over HOME.
    let p_xdg = tool_cache_dir_with(
        Some(OsStr::new("/tmp/xdg-cache")),
        Some(OsStr::new("/home/alice")),
        id1,
    )
    .expect("xdg dir");
    assert_eq!(
        p_xdg,
        PathBuf::from("/tmp/xdg-cache")
            .join("hilang")
            .join(id1.to_hex())
    );

    // Empty or unset XDG_CACHE_HOME falls back to $HOME/.cache/hilang/<tool_id>.
    let p_home = tool_cache_dir_with(Some(OsStr::new("")), Some(OsStr::new("/home/alice")), id1)
        .expect("home dir");
    assert_eq!(
        p_home,
        PathBuf::from("/home/alice")
            .join(".cache")
            .join("hilang")
            .join(id1.to_hex())
    );

    // Neither set returns NotFound.
    let err = tool_cache_dir_with(None, None, id1).expect_err("no cache env");
    assert_eq!(err.kind(), io::ErrorKind::NotFound);

    // Opening a store at a resolved tempdir path persists correctly.
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tool_cache_dir_with(Some(tmp.path().as_os_str()), None, id1).expect("dir");
    let store = Store::open(&dir).expect("open tool store");
    let h = store.put(b"cached-artifact").expect("put");
    assert_eq!(
        Store::open(&dir).expect("reopen").get(h).as_deref(),
        Some(b"cached-artifact".as_slice())
    );

    // `tool_key` is deterministic and sensitive to label & parts.
    assert_eq!(
        tool_key("ir", &[b"mod", b"v1"]),
        tool_key("ir", &[b"mod", b"v1"])
    );
    assert_ne!(
        tool_key("ir", &[b"mod", b"v1"]),
        tool_key("ir", &[b"mod", b"v2"])
    );
    assert_ne!(
        tool_key("ir", &[b"mod", b"v1"]),
        tool_key("bc", &[b"mod", b"v1"])
    );

    // Verify Evidence default & QueryResult struct fields match public API contract.
    let ev = Evidence {
        hash: h,
        deps: vec![id1],
    };
    let qr = hi_query::Result {
        value: b"ok".to_vec(),
        evidence: ev.clone(),
    };
    assert_eq!(qr.evidence, ev);
}

#[test]
fn custom_query_handler_and_direct_engine_run_track_dependencies() {
    struct PrefixHandler {
        prefix: Vec<u8>,
    }

    impl QueryHandler for PrefixHandler {
        fn compute(&self, ctx: &Context<'_>, key: &Key) -> std::result::Result<Vec<u8>, QueryError> {
            let mut out = self.prefix.clone();
            out.extend_from_slice(&ctx.read(key.inputs[0])?);
            Ok(out)
        }
    }

    let store = Arc::new(Store::in_memory());
    let blob = store.put(b"payload").expect("put");
    let engine = Arc::new(Engine::new(store));

    engine.register_handler(
        "prefix",
        PrefixHandler {
            prefix: b"pre:".to_vec(),
        },
    );

    let child_key = Key::new("prefix", vec![blob], 1);
    let engine_ref = Arc::clone(&engine);
    let child_ref = child_key.clone();
    engine.register("outer", move |_ctx, _key| {
        // Call `engine.run` directly instead of `ctx.run`: thread-local stack still tracks it!
        Ok(engine_ref.run(&child_ref)?.value)
    });

    let res = engine.run(&Key::new("outer", vec![], 1)).expect("outer");
    assert_eq!(res.value, b"pre:payload");
    assert_eq!(res.evidence.deps, vec![child_key.digest()]);
    assert_eq!(engine.computed(), 2);
}

#[test]
fn run_many_cross_thread_cycle_returns_cycle_error_without_deadlock() {
    let store = Arc::new(Store::in_memory());
    let engine = Arc::new(Engine::new(store));

    // P -> run_many([C0, C1, ..., C7]) -> P (dispatched across Rayon workers).
    let p_key = Key::new("parent", vec![], 1);
    let children: Vec<Key> = (0u64..8)
        .map(|i| Key::new("child", vec![Hash::bytes(&i.to_le_bytes())], 1))
        .collect();

    let children_for_p = children.clone();
    engine.register("parent", move |ctx, _key| {
        let res = ctx.engine().run_many(&children_for_p)?;
        Ok(res.into_iter().flat_map(|r| r.value).collect())
    });

    let p_for_c = p_key.clone();
    engine.register("child", move |ctx, _key| {
        // Every worker calls back into ancestor `parent` held by blocked calling thread.
        let r = ctx.run(&p_for_c)?;
        Ok(r.value)
    });

    let err = engine
        .run(&p_key)
        .expect_err("P -> run_many([C]) -> P must detect cycle instead of deadlocking");
    match err {
        QueryError::CycleDetected {
            kind,
            digest,
            chain,
        } => {
            assert_eq!(kind, "parent");
            assert_eq!(digest, p_key.digest());
            assert!(chain.len() >= 3, "expected [P, C, P], got {chain:?}");
            assert_eq!(chain.first(), Some(&p_key.digest()));
            assert_eq!(chain.last(), Some(&p_key.digest()));
        }
        other => panic!("expected CycleDetected, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn get_ref_checked_rejects_symlinks_and_missing_evidence_ref_is_cache_miss() {
    use std::os::unix::fs::symlink;

    let tmp = tempfile::tempdir().expect("tempdir");
    let store = Arc::new(Store::open(tmp.path()).expect("open"));

    // 1. Symlink in refs/ must be rejected as NonRegularObject by get_ref_checked.
    let key = Hash::bytes(b"symlink-ref-key");
    let target = Hash::bytes(b"target-val");
    let target_file = tmp.path().join("external_ref");
    std::fs::write(&target_file, target.to_hex()).expect("write external");
    symlink(&target_file, tmp.path().join("refs").join(key.to_hex())).expect("symlink");

    assert!(matches!(
        store.get_ref_checked(key),
        Err(hi_query::StoreError::NonRegularObject { hash }) if hash == key
    ));
    assert_eq!(store.get_ref(key), None);

    // 2. Missing evidence ref on disk must be treated as a cache miss (recompute & repair).
    let engine1 = Engine::new(Arc::clone(&store));
    let dep = store.put(b"dep-data").expect("put dep");
    engine1.register("q", move |ctx, _k| {
        let data = ctx.read(dep)?;
        Ok(data.to_vec())
    });
    let qk = Key::new("q", vec![dep], 1);
    let r1 = engine1.run(&qk).expect("first run");
    assert_eq!(r1.evidence.deps, vec![dep]);
    assert_eq!(engine1.computed(), 1);

    // Delete the evidence ref file on disk while leaving the value ref intact.
    let ev_ref_path = tmp
        .path()
        .join("refs")
        .join(evidence_key(qk.digest()).to_hex());
    assert!(ev_ref_path.exists());
    std::fs::remove_file(&ev_ref_path).expect("remove evidence ref");

    // A fresh store + engine must treat the missing evidence ref as a cache miss,
    // recompute, restore the evidence ref, and preserve non-empty `deps`.
    let store2 = Arc::new(Store::open(tmp.path()).expect("reopen"));
    let engine2 = Engine::new(store2);
    engine2.register("q", move |ctx, _k| {
        let data = ctx.read(dep)?;
        Ok(data.to_vec())
    });
    let r2 = engine2.run(&qk).expect("second run");
    assert_eq!(engine2.computed(), 1, "missing evidence ref must trigger recompute");
    assert_eq!(r2.evidence.deps, vec![dep]);
    assert!(ev_ref_path.exists(), "recompute must repair missing evidence ref");
}

#[test]
fn zstd_compression_and_bounded_memory_cache_eviction() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Write a highly compressible blob with zstd enabled, and a raw blob with zstd disabled.
    let zstd_store = Store::open(tmp.path())
        .expect("open zstd")
        .with_zstd(true)
        .with_max_memory_entries(2);
    let big_payload = vec![b'A'; 16 * 1024];
    let h_comp = zstd_store.put(&big_payload).expect("put compressed");

    let on_disk = std::fs::read(tmp.path().join("objects").join(h_comp.to_hex())).expect("read");
    assert!(on_disk.starts_with(b"HIZS"), "expected HIZS zstd header");
    assert!(
        on_disk.len() < 1024,
        "expected strong zstd compression, got {} bytes",
        on_disk.len()
    );

    // A raw-mode store transparently reads zstd-compressed blobs, and vice versa.
    let raw_store = Store::open(tmp.path()).expect("open raw");
    assert_eq!(
        raw_store.get(h_comp).as_deref(),
        Some(big_payload.as_slice())
    );
    let raw_payload = b"HIZS-not-actually-zstd-legacy-blob";
    let h_raw = raw_store.put(raw_payload).expect("put raw");
    assert_eq!(
        zstd_store.get(h_raw).as_deref(),
        Some(raw_payload.as_slice())
    );

    // Verify Store bounded in-memory eviction (cap = 2).
    let _h3 = zstd_store.put(b"third").expect("put 3");
    let _h4 = zstd_store.put(b"fourth").expect("put 4");
    assert!(
        zstd_store.cached_blob_count() <= 2,
        "expected <= 2 cached blobs, got {}",
        zstd_store.cached_blob_count()
    );

    // Verify Engine bounded in-memory eviction (cap = 3).
    let engine = Engine::new(Arc::new(raw_store)).with_max_memory_entries(3);
    engine.register("echo", |_ctx, k| Ok(k.inputs[0].as_bytes().to_vec()));
    for i in 0u64..10 {
        let k = Key::new("echo", vec![Hash::bytes(&i.to_le_bytes())], 1);
        let r = engine.run(&k).expect("run");
        assert_eq!(r.value.len(), 32);
    }
    assert!(
        engine.cached_entry_count() <= 3,
        "expected <= 3 cached query entries, got {}",
        engine.cached_entry_count()
    );

    // Verify try_tool_id matches tool_id and streaming non-ELF hashing matches tool_id_from_bytes.
    assert_eq!(hi_query::try_tool_id().expect("try_tool_id"), tool_id());
    let non_elf = tmp.path().join("fake-bin");
    let bin_bytes = vec![0x42u8; 200 * 1024];
    std::fs::write(&non_elf, &bin_bytes).expect("write fake bin");
    assert_eq!(
        tool_id_from_executable(&non_elf).expect("stream hash"),
        tool_id_from_bytes(&bin_bytes)
    );
}
