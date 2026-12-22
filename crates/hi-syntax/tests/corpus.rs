//! Full-corpus verification across `std/`, `testdata/` (including `reject/`,
//! `kernel/`, `bootstrap/`), and `benchmarks/`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use hi_hash::Hash;
use hi_syntax::{content_hash, decode, encode, format, parse, parse_many_parallel, tree_diff};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn collect_hi_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.exists() {
        return;
    }
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|e| e.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_hi_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("hi")
            && path.file_name().and_then(|s| s.to_str()) != Some("BUILD.hi")
        {
            out.push(path);
        }
    }
}

#[test]
fn full_corpus_parse_format_roundtrip_and_parallel() {
    let root = repo_root();
    let mut paths = Vec::new();
    collect_hi_files(&root.join("std"), &mut paths);
    let std_count = paths.len();
    assert!(
        std_count >= 80,
        "expected >= 80 std/*.hi files, found {std_count}"
    );
    collect_hi_files(&root.join("testdata"), &mut paths);
    collect_hi_files(&root.join("benchmarks"), &mut paths);
    assert!(
        paths.len() >= 500,
        "expected >= 500 corpus .hi files, found {}",
        paths.len()
    );

    let sources: Vec<(PathBuf, Vec<u8>, Hash)> = paths
        .into_iter()
        .map(|p| {
            let bytes = fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            let h = Hash::bytes(&bytes);
            (p, bytes, h)
        })
        .collect();

    let total_bytes: usize = sources.iter().map(|(_, b, _)| b.len()).sum();

    // 1. Parallel parse across the entire corpus.
    let inputs: Vec<(&[u8], Hash)> = sources.iter().map(|(_, b, h)| (b.as_slice(), *h)).collect();
    let t_par = Instant::now();
    let results = parse_many_parallel(&inputs);
    let par_elapsed = t_par.elapsed();

    let mut parsed_count = 0usize;
    let mut failures = Vec::new();

    for ((path, _, _), res) in sources.iter().zip(results) {
        let rel = path.strip_prefix(&root).unwrap_or(path);
        let file = match res {
            Ok(f) => f,
            Err(err) => {
                failures.push(format!("{}: parse error: {err}", rel.display()));
                continue;
            }
        };
        parsed_count += 1;

        // 2. Format roundtrip + tree_diff + idempotence.
        let formatted = format(&file);
        let second = match parse(formatted.as_bytes(), Hash::bytes(formatted.as_bytes())) {
            Ok(f) => f,
            Err(err) => {
                failures.push(format!(
                    "{}: formatted source failed to parse: {err}\n{formatted}",
                    rel.display()
                ));
                continue;
            }
        };
        if let Some(diff) = tree_diff(&file, &second) {
            failures.push(format!(
                "{}: formatting changed tree at {diff}\n{formatted}",
                rel.display()
            ));
            continue;
        }
        let again = format(&second);
        if formatted != again {
            failures.push(format!(
                "{}: formatting not idempotent",
                rel.display()
            ));
            continue;
        }
    }

    assert!(
        failures.is_empty(),
        "{} corpus failures (out of {} files):\n{}",
        failures.len(),
        sources.len(),
        failures.iter().take(10).cloned().collect::<Vec<_>>().join("\n---\n")
    );

    // 3. Spot-check codec encode/decode/content_hash on all std/ files.
    let t_codec = Instant::now();
    for (path, bytes, hash) in sources.iter().take(std_count) {
        let f = parse(bytes, *hash).expect("std file parses");
        let encoded = encode(&f).expect("encode succeeds");
        let ch = content_hash(&f).expect("content_hash succeeds");
        assert_eq!(ch, Hash::bytes(&encoded), "{}", path.display());
        let decoded = decode(&encoded, *hash).expect("decode succeeds");
        assert_eq!(
            tree_diff(&f, &decoded),
            None,
            "codec roundtrip diff for {}",
            path.display()
        );
    }
    let codec_elapsed = t_codec.elapsed();

    eprintln!(
        "CORPUS OK: {parsed_count} files ({total_bytes} bytes, {std_count} std) \
         parallel-parsed in {:.2}ms ({:.1} MB/s); {std_count} std codec roundtrips in {:.2}ms",
        par_elapsed.as_secs_f64() * 1e3,
        (total_bytes as f64 / (1024.0 * 1024.0)) / par_elapsed.as_secs_f64().max(1e-9),
        codec_elapsed.as_secs_f64() * 1e3,
    );
}
