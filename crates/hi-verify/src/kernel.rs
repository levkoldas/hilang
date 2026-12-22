//! Kernel accept/reject corpus verifier (`<corpus>/accept/*.hi` and `<corpus>/reject/*.hi`).

use std::path::{Path, PathBuf};

use hi_compiler::Options;
use rayon::prelude::*;

use crate::error::{Case, VerifyError};
use crate::reject::check_rejection;
use crate::source::first_error_text;

/// Runs the kernel accept/reject corpus under `dir` in parallel via Rayon:
/// - Every `dir/accept/*.hi` must pass `hi_compiler::compile` (`emit = "check"`).
/// - Every `dir/reject/*.hi` must fail with the diagnostic declared by its
///   `// expect-error:` directive, and that code must be `E.ELABORATE` or `E.CHECK`.
pub fn kernel_corpus(dir: &Path, opt: &Options) -> Result<Vec<Case>, VerifyError> {
    let mut entries: Vec<(bool, PathBuf, Vec<u8>)> = Vec::new();
    for (is_accept, sub) in [(true, "accept"), (false, "reject")] {
        let sub_dir = dir.join(sub);
        if !sub_dir.is_dir() {
            continue;
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(&sub_dir)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("hi"))
            .collect();
        files.sort();
        for path in files {
            let src = std::fs::read(&path)?;
            entries.push((is_accept, path, src));
        }
    }

    let cases: Vec<Case> = entries
        .par_iter()
        .map(|(is_accept, path, src)| {
            let name = path.to_string_lossy().into_owned();
            if *is_accept {
                let mut o = opt.clone();
                o.emit = "check".to_owned();
                o.source_path = Some(path.clone());
                match hi_compiler::Program::frontend(src, &o) {
                    Ok((_, rep)) => Case::pass(
                        name,
                        "kernel",
                        "accept",
                        format!("{} obligations", rep.obligations),
                    ),
                    Err(err) => Case::fail(
                        name,
                        "kernel",
                        "accept",
                        format!("rejected: {}", first_error_text(&err.diagnostics, &err.message)),
                    ),
                }
            } else {
                match check_rejection(path, src, opt) {
                    Ok((want, detail)) => {
                        if want.code != "E.ELABORATE" && want.code != "E.CHECK" {
                            Case::fail(
                                name,
                                "kernel",
                                "reject",
                                format!(
                                    "declares {}: a kernel corpus entry is rejected by elaboration or the kernel",
                                    want.code
                                ),
                            )
                        } else {
                            Case::pass(name, "kernel", "reject", detail)
                        }
                    }
                    Err(err) => Case::fail(name, "kernel", "reject", err),
                }
            }
        })
        .collect();

    Ok(cases)
}
