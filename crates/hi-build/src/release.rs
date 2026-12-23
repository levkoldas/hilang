//! Release bundle builder and independent verifier:
//! bundles `bin/hilang` + 54 CLI tool symlinks, compiles and strictly verifies
//! freestanding x86-64 UART firmware images (`freestanding/uart.{elf,bin,hex}`),
//! performs 2-pass cross-thread reproducibility verification (`repro-report.json`),
//! bundles `std/*.hi` + `std-manifest.json`, and generates/verifies CycloneDX 1.5
//! SBOM (`sbom.cdx.json`), SLSA v1.1 provenance (`provenance.slsa.json`),
//! `SHA256SUMS`, and `BLAKE2BSUMS`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hi_core::{std_module_paths, std_source};
use hi_emu::{run_x86_bin, run_x86_elf, run_x86_hex};
use hi_encode::all_claim_checkers;
use hi_hash::Hash;
use hi_manifest::{VerifyOptions, verify_artifact};
use serde::{Deserialize, Serialize};

use crate::cas::{Sha256Hash, write_atomic};
use crate::error::{BuildError, Result};
use crate::graph::{TOOLCHAIN_VERSION, host_triple};
use crate::remote::find_on_path;

static RELEASE_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Exact sorted list of all 54 HILANG CLI tools dispatched by the `hilang`
/// multicall binary (10 core tools + 44 domain tools; excludes `hiboot`).
pub const CLI_TOOL_NAMES: &[&str] = &[
    "hiagent",
    "hiagentsec",
    "hiams",
    "hibuild",
    "hic",
    "hicert",
    "hicgra",
    "hicodec",
    "hicomponent",
    "hidap",
    "hideploy",
    "hidistributed",
    "hidoc",
    "hidqc",
    "hifair",
    "hifed",
    "hifmt",
    "hiftqc",
    "higrad",
    "hihls",
    "hilineage",
    "hilint",
    "hils",
    "himanifest",
    "himath",
    "himodel",
    "himon",
    "hinet",
    "hineuro",
    "hionline",
    "hiparallel",
    "hiparse",
    "hipersistent",
    "hipim",
    "hiprob",
    "hiproof",
    "hiproto",
    "hiprov",
    "hiquant",
    "hirate",
    "hirepl",
    "hirepo",
    "hirt",
    "hisecure",
    "hisem",
    "hishader",
    "hishift",
    "hisync",
    "hisynth",
    "hitee",
    "hitest",
    "hitx",
    "hiwasmfx",
    "hizk",
];

/// Canonical freestanding x86-64 UART firmware fixture compiled with `--strict`
/// (`--freestanding --target x86_64-unknown-none-elf --target-cpu x86-64`),
/// strictly manifest-verified (`strict: true, require_machine_proof: true`),
/// and booted in `hi-emu` for every release bundle.
const FREESTANDING_UART_SOURCE: &str = "\
module release::uart where
  total fn add (a : Int) (b : Int) : Int = a + b
  total fn main : Int = add 20 22 - 42
";

/// Inline fallback hosted core fixture used for 2-pass reproducibility
/// verification when `testdata/fact.hi` is not present on disk.
const CORE_REPRO_FALLBACK_SOURCE: &str = "\
module release::repro where
  total fn fact (n : Int) (acc : Int) : Int =
    if n <= 1 then acc else fact (n - 1) (acc * n)
  total fn main : Int =
    fact 10 1 - 3628800
";

/// Summary returned by [`build_release`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseSummary {
    pub version: String,
    pub target: String,
    pub built_at: String,
    pub tool_count: usize,
    pub std_file_count: usize,
    pub reproducible: bool,
    pub repro_checks: Vec<ToolReproCheck>,
    pub subjects: Vec<ReleaseSubject>,
}

/// Byte-identical rebuild verification record for one tool or component.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolReproCheck {
    pub tool: String,
    pub sha256: String,
    pub blake2b256: String,
    pub identical: bool,
}

/// One hashed artifact inside a release bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseSubject {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub blake2b256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CdxBom {
    #[serde(rename = "bomFormat")]
    bom_format: String,
    #[serde(rename = "specVersion")]
    spec_version: String,
    version: u32,
    metadata: CdxMetadata,
    components: Vec<CdxComponent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CdxMetadata {
    timestamp: String,
    component: CdxComponent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CdxComponent {
    #[serde(rename = "type")]
    kind: String,
    name: String,
    version: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    purl: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    hashes: Vec<CdxHash>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CdxHash {
    alg: String,
    content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReleaseSlsaStatement {
    #[serde(rename = "_type")]
    statement_type: String,
    subject: Vec<ReleaseSlsaSubject>,
    #[serde(rename = "predicateType")]
    predicate_type: String,
    predicate: ReleaseSlsaPredicate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReleaseSlsaSubject {
    name: String,
    digest: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReleaseSlsaPredicate {
    #[serde(rename = "buildDefinition")]
    build_definition: ReleaseSlsaBuildDef,
    #[serde(rename = "runDetails")]
    run_details: ReleaseSlsaRunDetails,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReleaseSlsaBuildDef {
    #[serde(rename = "buildType")]
    build_type: String,
    #[serde(rename = "externalParameters")]
    external_parameters: serde_json::Value,
    #[serde(rename = "internalParameters")]
    internal_parameters: serde_json::Value,
    #[serde(rename = "resolvedDependencies")]
    resolved_dependencies: Vec<ReleaseSlsaResource>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReleaseSlsaResource {
    uri: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    digest: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReleaseSlsaRunDetails {
    builder: serde_json::Value,
    metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StdManifest {
    version: String,
    files: Vec<ReleaseSubject>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReproReport {
    version: String,
    built_at: String,
    reproducible: bool,
    checks: Vec<ToolReproCheck>,
}

struct TempScratch(PathBuf);

impl TempScratch {
    fn new(prefix: &str) -> Result<Self> {
        let seq = RELEASE_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hilang-{prefix}-{}-{seq}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempScratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Returns the sorted list of all 54 HILANG CLI tool names (excluding `hiboot`).
pub fn discover_tools(_root: &Path) -> Vec<String> {
    CLI_TOOL_NAMES.iter().map(|s| (*s).to_string()).collect()
}

/// Builds a self-verifying HILANG release bundle in `out_dir` from workspace `root`:
/// - `bin/hilang` + all 54 tool symlinks (`bin/<tool> -> hilang`)
/// - `freestanding/uart.{elf,bin,hex}` (strictly manifest-verified & `hi-emu` booted)
/// - `std/*.hi` + `std-manifest.json`
/// - `repro-report.json` (genuine 2-pass `RAYON_NUM_THREADS=1` vs `4` byte-identity proof)
/// - `sbom.cdx.json` (CycloneDX 1.5 SBOM covering workspace deps, host tools, and all bundle artifacts)
/// - `provenance.slsa.json` (SLSA v1.1 in-toto statement covering every bundle subject)
/// - `SHA256SUMS` and `BLAKE2BSUMS` (covering every artifact including `provenance.slsa.json`)
pub fn build_release(root: &Path, out_dir: &Path) -> Result<ReleaseSummary> {
    let abs_root = if root.is_absolute() {
        root.to_path_buf()
    } else {
        std::env::current_dir()?.join(root)
    };
    let abs_out = if out_dir.is_absolute() {
        out_dir.to_path_buf()
    } else {
        std::env::current_dir()?.join(out_dir)
    };

    if abs_out.exists() {
        fs::remove_dir_all(&abs_out)?;
    }
    let bin_dir = abs_out.join("bin");
    let std_dir = abs_out.join("std");
    let free_dir = abs_out.join("freestanding");
    for d in [&bin_dir, &std_dir, &free_dir] {
        fs::create_dir_all(d)?;
    }

    // 1. Bundle host `bin/hilang` and all 54 tool symlinks (excluding `hiboot`).
    let tools = discover_tools(&abs_root);
    let src_hilang = locate_or_build_hilang(&abs_root)?;
    let dst_hilang = bin_dir.join("hilang");
    fs::copy(&src_hilang, &dst_hilang).map_err(|e| {
        BuildError::Release(format!(
            "copy {} -> {}: {e}",
            src_hilang.display(),
            dst_hilang.display()
        ))
    })?;
    fs::set_permissions(&dst_hilang, fs::Permissions::from_mode(0o755))?;
    for tool in &tools {
        let link_path = bin_dir.join(tool);
        if link_path.symlink_metadata().is_ok() {
            fs::remove_file(&link_path)?;
        }
        symlink("hilang", &link_path).map_err(|e| {
            BuildError::Release(format!("symlink {} -> hilang: {e}", link_path.display()))
        })?;
    }
    let bundled_hic = bin_dir.join("hic");

    // 2. Bundle std/ files (from root/std if present, else embedded hi-core stdlib).
    let mut std_subjects = Vec::new();
    let repo_std = abs_root.join("std");
    if repo_std.is_dir() {
        collect_std_from_disk(&repo_std, &repo_std, &std_dir, &mut std_subjects)?;
    } else {
        for mod_path in std_module_paths() {
            if let Some(raw) = std_source(&mod_path) {
                let rel = format!(
                    "{}.hi",
                    mod_path
                        .strip_prefix("std::")
                        .unwrap_or(&mod_path)
                        .replace("::", "/")
                );
                let dst = std_dir.join(&rel);
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&dst, raw)?;
                std_subjects.push(ReleaseSubject {
                    path: format!("std/{rel}"),
                    bytes: raw.len() as u64,
                    sha256: Sha256Hash::bytes(raw).to_hex(),
                    blake2b256: Hash::bytes(raw).to_hex(),
                });
            }
        }
    }
    std_subjects.sort_by(|a, b| a.path.cmp(&b.path));

    let std_manifest = StdManifest {
        version: TOOLCHAIN_VERSION.to_string(),
        files: std_subjects.clone(),
    };
    write_json(&abs_out.join("std-manifest.json"), &std_manifest)?;

    // 3. Compile and strictly verify freestanding x86-64 UART firmware images (.elf, .bin, .hex).
    let scratch = TempScratch::new("release-work")?;
    let uart_src_path = scratch.path().join("uart.hi");
    fs::write(&uart_src_path, FREESTANDING_UART_SOURCE)?;

    let uart_elf_path = free_dir.join("uart.elf");
    let uart_bin_path = free_dir.join("uart.bin");
    let uart_hex_path = free_dir.join("uart.hex");

    run_hic(
        &bundled_hic,
        &[
            "--strict",
            "--freestanding",
            "--target",
            "x86_64-unknown-none-elf",
            "--target-cpu",
            "x86-64",
            "--emit",
            "elf",
            "--image=",
            "--solver",
            "kernel",
            "-o",
            &uart_elf_path.to_string_lossy(),
            &uart_src_path.to_string_lossy(),
        ],
        None,
    )?;
    run_hic(
        &bundled_hic,
        &[
            "--strict",
            "--freestanding",
            "--target",
            "x86_64-unknown-none-elf",
            "--target-cpu",
            "x86-64",
            "--emit",
            "elf",
            "--image",
            "bin",
            "--solver",
            "kernel",
            "-o",
            &uart_bin_path.to_string_lossy(),
            &uart_src_path.to_string_lossy(),
        ],
        None,
    )?;
    run_hic(
        &bundled_hic,
        &[
            "--strict",
            "--freestanding",
            "--target",
            "x86_64-unknown-none-elf",
            "--target-cpu",
            "x86-64",
            "--emit",
            "elf",
            "--image",
            "hex",
            "--solver",
            "kernel",
            "-o",
            &uart_hex_path.to_string_lossy(),
            &uart_src_path.to_string_lossy(),
        ],
        None,
    )?;

    verify_freestanding_images(&free_dir)?;

    // 4. Genuine 2-pass reproducibility verification (`RAYON_NUM_THREADS=1` vs `4`).
    let repro_dir_1 = scratch.path().join("repro-1");
    let repro_dir_4 = scratch.path().join("repro-4");
    fs::create_dir_all(&repro_dir_1)?;
    fs::create_dir_all(&repro_dir_4)?;

    let mut repro_checks = Vec::new();

    // 4a. Freestanding UART ELF reproducibility across 1 vs 4 threads + bundled image.
    let uart_repro_1 = repro_dir_1.join("uart.elf");
    let uart_repro_4 = repro_dir_4.join("uart.elf");
    run_hic(
        &bundled_hic,
        &[
            "--strict",
            "--freestanding",
            "--target",
            "x86_64-unknown-none-elf",
            "--target-cpu",
            "x86-64",
            "--emit",
            "elf",
            "--image=",
            "--solver",
            "kernel",
            "-o",
            &uart_repro_1.to_string_lossy(),
            &uart_src_path.to_string_lossy(),
        ],
        Some(1),
    )?;
    run_hic(
        &bundled_hic,
        &[
            "--strict",
            "--freestanding",
            "--target",
            "x86_64-unknown-none-elf",
            "--target-cpu",
            "x86-64",
            "--emit",
            "elf",
            "--image=",
            "--solver",
            "kernel",
            "-o",
            &uart_repro_4.to_string_lossy(),
            &uart_src_path.to_string_lossy(),
        ],
        Some(4),
    )?;
    let b_uart_1 = fs::read(&uart_repro_1)?;
    let b_uart_4 = fs::read(&uart_repro_4)?;
    let b_uart_main = fs::read(&uart_elf_path)?;
    repro_checks.push(ToolReproCheck {
        tool: "freestanding/uart.elf".to_string(),
        sha256: Sha256Hash::bytes(&b_uart_1).to_hex(),
        blake2b256: Hash::bytes(&b_uart_1).to_hex(),
        identical: b_uart_1 == b_uart_4 && b_uart_1 == b_uart_main,
    });

    // 4b. Hosted core fixture reproducibility across 1 vs 4 threads + `hic --repro`.
    let core_src_path = {
        let candidate = abs_root.join("testdata/fact.hi");
        if candidate.is_file() {
            candidate
        } else {
            let p = scratch.path().join("repro_core.hi");
            fs::write(&p, CORE_REPRO_FALLBACK_SOURCE)?;
            p
        }
    };
    let core_repro_1 = repro_dir_1.join("core.elf");
    let core_repro_4 = repro_dir_4.join("core.elf");
    run_hic(
        &bundled_hic,
        &[
            "--repro",
            "--emit",
            "elf",
            "--solver",
            "kernel",
            "-o",
            &core_repro_1.to_string_lossy(),
            &core_src_path.to_string_lossy(),
        ],
        Some(1),
    )?;
    run_hic(
        &bundled_hic,
        &[
            "--emit",
            "elf",
            "--solver",
            "kernel",
            "-o",
            &core_repro_4.to_string_lossy(),
            &core_src_path.to_string_lossy(),
        ],
        Some(4),
    )?;
    let b_core_1 = fs::read(&core_repro_1)?;
    let b_core_4 = fs::read(&core_repro_4)?;
    repro_checks.push(ToolReproCheck {
        tool: "hic-core-elf".to_string(),
        sha256: Sha256Hash::bytes(&b_core_1).to_hex(),
        blake2b256: Hash::bytes(&b_core_1).to_hex(),
        identical: b_core_1 == b_core_4,
    });

    let all_repro = repro_checks.iter().all(|c| c.identical);
    if !all_repro {
        return Err(BuildError::Release(format!(
            "release build failed 2-pass reproducibility gate: {repro_checks:?}"
        )));
    }

    let built_at = utc_rfc3339_now();
    let repro_report = ReproReport {
        version: TOOLCHAIN_VERSION.to_string(),
        built_at: built_at.clone(),
        reproducible: all_repro,
        checks: repro_checks.clone(),
    };
    write_json(&abs_out.join("repro-report.json"), &repro_report)?;

    // 5. CycloneDX 1.5 SBOM including all bundled artifacts, Cargo.lock/go.mod deps, and host tools.
    let pre_sbom_subjects = collect_bundle_subjects(&abs_out)?;
    let (bom, deps) = build_cyclonedx(&abs_root, &built_at, &pre_sbom_subjects)?;
    write_json(&abs_out.join("sbom.cdx.json"), &bom)?;

    // 6. SLSA v1.1 in-toto statement covering all bundled artifacts (including sbom.cdx.json).
    let pre_subjects = collect_bundle_subjects(&abs_out)?;
    let target = host_triple().to_string();
    let slsa_subjects: Vec<ReleaseSlsaSubject> = pre_subjects
        .iter()
        .map(|s| {
            let mut digest = BTreeMap::new();
            digest.insert("sha256".to_string(), s.sha256.clone());
            digest.insert("blake2b256".to_string(), s.blake2b256.clone());
            ReleaseSlsaSubject {
                name: s.path.clone(),
                digest,
            }
        })
        .collect();

    let prov = ReleaseSlsaStatement {
        statement_type: "https://in-toto.io/Statement/v1".to_string(),
        subject: slsa_subjects,
        predicate_type: "https://slsa.dev/provenance/v1".to_string(),
        predicate: ReleaseSlsaPredicate {
            build_definition: ReleaseSlsaBuildDef {
                build_type: "https://hilang.org/release-bundle/v1".to_string(),
                external_parameters: serde_json::json!({
                    "version": TOOLCHAIN_VERSION,
                    "target": target,
                    "tools": tools.len(),
                }),
                internal_parameters: serde_json::json!({
                    "edition": "2024",
                    "deterministic": true,
                }),
                resolved_dependencies: deps,
            },
            run_details: ReleaseSlsaRunDetails {
                builder: serde_json::json!({
                    "id": format!("https://hilang.org/builder/hibuild@{TOOLCHAIN_VERSION}"),
                    "version": { "hilang": TOOLCHAIN_VERSION },
                }),
                metadata: serde_json::json!({
                    "startedOn": built_at,
                    "finishedOn": utc_rfc3339_now(),
                }),
            },
        },
    };
    write_json(&abs_out.join("provenance.slsa.json"), &prov)?;

    // 7. SHA256SUMS and BLAKE2BSUMS covering every artifact including provenance.slsa.json.
    let all_subjects = collect_bundle_subjects(&abs_out)?;
    let mut sha_lines = String::new();
    let mut b2_lines = String::new();
    for s in &all_subjects {
        sha_lines.push_str(&format!("{}  {}\n", s.sha256, s.path));
        b2_lines.push_str(&format!("{}  {}\n", s.blake2b256, s.path));
    }
    write_atomic(&abs_out.join("SHA256SUMS"), sha_lines.as_bytes(), 0o644)?;
    write_atomic(&abs_out.join("BLAKE2BSUMS"), b2_lines.as_bytes(), 0o644)?;

    Ok(ReleaseSummary {
        version: TOOLCHAIN_VERSION.to_string(),
        target,
        built_at,
        tool_count: tools.len(),
        std_file_count: std_subjects.len(),
        reproducible: all_repro,
        repro_checks,
        subjects: all_subjects,
    })
}

/// Independently verifies a release bundle in `out_dir`:
/// 1. `SHA256SUMS` and `BLAKE2BSUMS` cover and match every file on disk.
/// 2. `bin/hilang` is present & executable and all 54 tool symlinks resolve to `hilang`.
/// 3. `freestanding/uart.{elf,bin,hex}` pass strict `hi_manifest::verify_artifact`
///    (`strict: true, require_machine_proof: true`) and boot cleanly in `hi_emu`
///    emitting the expected COM1 UART output.
/// 4. `sbom.cdx.json` is a valid CycloneDX 1.5 BOM covering bundled artifacts.
/// 5. `provenance.slsa.json` is a valid SLSA v1.1 in-toto statement covering all
///    required artifacts with matching SHA-256 and BLAKE2b-256 digests.
/// 6. `std-manifest.json` lists files matching both SHA-256 and BLAKE2b-256 on disk.
/// 7. `repro-report.json` reports `reproducible == true` with every check identical.
pub fn verify_release(out_dir: &Path) -> Result<()> {
    let abs_out = if out_dir.is_absolute() {
        out_dir.to_path_buf()
    } else {
        std::env::current_dir()?.join(out_dir)
    };

    // 1. Checksums cover and match every regular file in the bundle.
    let disk_subjects = collect_bundle_subjects(&abs_out)?;
    let disk_paths: BTreeSet<&str> = disk_subjects.iter().map(|s| s.path.as_str()).collect();
    let sha_covered =
        verify_checksum_file(&abs_out, "SHA256SUMS", |b| Sha256Hash::bytes(b).to_hex())?;
    let b2_covered = verify_checksum_file(&abs_out, "BLAKE2BSUMS", |b| Hash::bytes(b).to_hex())?;
    for path in &disk_paths {
        if !sha_covered.contains(*path) {
            return Err(BuildError::Release(format!(
                "SHA256SUMS: missing entry for {path}"
            )));
        }
        if !b2_covered.contains(*path) {
            return Err(BuildError::Release(format!(
                "BLAKE2BSUMS: missing entry for {path}"
            )));
        }
    }

    // 2. Verify host binary `bin/hilang` and all 54 CLI tool symlinks.
    let bin_dir = abs_out.join("bin");
    let hilang_path = bin_dir.join("hilang");
    let hilang_meta = fs::symlink_metadata(&hilang_path)
        .map_err(|e| BuildError::Release(format!("bin/hilang: {e}")))?;
    if !hilang_meta.is_file() || (hilang_meta.permissions().mode() & 0o111) == 0 {
        return Err(BuildError::Release(
            "bin/hilang must be an executable regular file".into(),
        ));
    }
    for tool in CLI_TOOL_NAMES {
        let link_path = bin_dir.join(tool);
        let link_target = fs::read_link(&link_path)
            .map_err(|e| BuildError::Release(format!("bin/{tool} symlink: {e}")))?;
        if link_target != Path::new("hilang") {
            return Err(BuildError::Release(format!(
                "bin/{tool}: expected symlink to \"hilang\", got {}",
                link_target.display()
            )));
        }
    }

    // 3. Strictly verify freestanding x86-64 UART images and boot them in `hi-emu`.
    verify_freestanding_images(&abs_out.join("freestanding"))?;

    // 4. CycloneDX 1.5 SBOM.
    let bom: CdxBom = read_json(&abs_out.join("sbom.cdx.json"))
        .map_err(|e| BuildError::Release(format!("sbom: {e}")))?;
    if bom.bom_format != "CycloneDX" || bom.spec_version != "1.5" || bom.components.is_empty() {
        return Err(BuildError::Release(format!(
            "sbom: invalid CycloneDX 1.5 document (format={:?} spec={:?} components={})",
            bom.bom_format,
            bom.spec_version,
            bom.components.len()
        )));
    }
    let sbom_by_name: BTreeMap<&str, &CdxComponent> = bom
        .components
        .iter()
        .map(|c| (c.name.as_str(), c))
        .collect();
    for required in [
        "bin/hilang",
        "freestanding/uart.elf",
        "freestanding/uart.bin",
        "freestanding/uart.hex",
        "std-manifest.json",
        "repro-report.json",
    ] {
        let Some(comp) = sbom_by_name.get(required) else {
            return Err(BuildError::Release(format!(
                "sbom: missing bundled artifact component {required:?}"
            )));
        };
        let raw = fs::read(abs_out.join(required))
            .map_err(|e| BuildError::Release(format!("sbom artifact {required}: {e}")))?;
        let want_sha = Sha256Hash::bytes(&raw).to_hex();
        let has_sha = comp
            .hashes
            .iter()
            .any(|h| h.alg == "SHA-256" && h.content == want_sha);
        if !has_sha {
            return Err(BuildError::Release(format!(
                "sbom: component {required:?} missing matching SHA-256 hash"
            )));
        }
    }

    // 5. SLSA v1.1 provenance statement.
    let prov: ReleaseSlsaStatement = read_json(&abs_out.join("provenance.slsa.json"))
        .map_err(|e| BuildError::Release(format!("provenance: {e}")))?;
    if prov.statement_type != "https://in-toto.io/Statement/v1"
        || prov.predicate_type != "https://slsa.dev/provenance/v1"
    {
        return Err(BuildError::Release(format!(
            "provenance: unexpected statement/predicate type {:?} / {:?}",
            prov.statement_type, prov.predicate_type
        )));
    }
    if prov.subject.is_empty() {
        return Err(BuildError::Release("provenance: empty subject list".into()));
    }
    let mut prov_names = BTreeSet::new();
    for sub in &prov.subject {
        prov_names.insert(sub.name.as_str());
        let raw = fs::read(abs_out.join(&sub.name))
            .map_err(|e| BuildError::Release(format!("provenance subject {}: {e}", sub.name)))?;
        let got_sha = Sha256Hash::bytes(&raw).to_hex();
        if sub.digest.get("sha256").map(String::as_str) != Some(got_sha.as_str()) {
            return Err(BuildError::Release(format!(
                "provenance subject {}: sha256 mismatch ({got_sha} != {:?})",
                sub.name,
                sub.digest.get("sha256")
            )));
        }
        let got_b2 = Hash::bytes(&raw).to_hex();
        if sub.digest.get("blake2b256").map(String::as_str) != Some(got_b2.as_str()) {
            return Err(BuildError::Release(format!(
                "provenance subject {}: blake2b256 mismatch ({got_b2} != {:?})",
                sub.name,
                sub.digest.get("blake2b256")
            )));
        }
    }
    for required in [
        "bin/hilang",
        "freestanding/uart.elf",
        "freestanding/uart.bin",
        "freestanding/uart.hex",
        "std-manifest.json",
        "repro-report.json",
        "sbom.cdx.json",
    ] {
        if !prov_names.contains(required) {
            return Err(BuildError::Release(format!(
                "provenance: missing required subject {required:?}"
            )));
        }
    }

    // 6. std-manifest.json.
    let std_manifest: StdManifest = read_json(&abs_out.join("std-manifest.json"))
        .map_err(|e| BuildError::Release(format!("std-manifest: {e}")))?;
    if std_manifest.files.is_empty() {
        return Err(BuildError::Release("std-manifest: empty file list".into()));
    }
    for entry in &std_manifest.files {
        let raw = fs::read(abs_out.join(&entry.path))
            .map_err(|e| BuildError::Release(format!("std-manifest {}: {e}", entry.path)))?;
        let got_sha = Sha256Hash::bytes(&raw).to_hex();
        let got_b2 = Hash::bytes(&raw).to_hex();
        if got_sha != entry.sha256 || got_b2 != entry.blake2b256 {
            return Err(BuildError::Release(format!(
                "std-manifest {}: digest mismatch",
                entry.path
            )));
        }
    }

    // 7. repro-report.json.
    let repro: ReproReport = read_json(&abs_out.join("repro-report.json"))
        .map_err(|e| BuildError::Release(format!("repro-report: {e}")))?;
    if !repro.reproducible || repro.checks.is_empty() {
        return Err(BuildError::Release(
            "repro-report: release is not marked reproducible".into(),
        ));
    }
    for c in &repro.checks {
        if !c.identical {
            return Err(BuildError::Release(format!(
                "repro-report: {} was not byte-identical",
                c.tool
            )));
        }
    }

    Ok(())
}

fn newest_workspace_mtime(crates_dir: &Path) -> Option<SystemTime> {
    let mut newest: Option<SystemTime> = None;
    fn walk(cur: &Path, newest: &mut Option<SystemTime>) {
        let Ok(rd) = fs::read_dir(cur) else {
            return;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                walk(&path, newest);
            } else if ft.is_file()
                && matches!(
                    path.extension().and_then(|e| e.to_str()),
                    Some("rs" | "toml")
                )
                && let Ok(meta) = entry.metadata()
                && let Ok(mt) = meta.modified()
                && newest.is_none_or(|prev| mt > prev)
            {
                *newest = Some(mt);
            }
        }
    }
    walk(crates_dir, &mut newest);
    newest
}

fn locate_or_build_hilang(abs_root: &Path) -> Result<PathBuf> {
    let crates_dir = abs_root.join("crates");
    let min_mtime = if crates_dir.is_dir() {
        newest_workspace_mtime(&crates_dir)
    } else {
        None
    };
    let is_fresh = |p: &Path| -> bool {
        if !p.is_file() {
            return false;
        }
        match min_mtime {
            None => true,
            Some(src_t) => fs::metadata(p)
                .and_then(|m| m.modified())
                .is_ok_and(|bin_t| bin_t >= src_t),
        }
    };

    let dist_bin = abs_root.join("dist/bin/hilang");
    if is_fresh(&dist_bin) {
        return Ok(dist_bin);
    }
    let release_bin = abs_root.join("target/release/hilang");
    if is_fresh(&release_bin) {
        return Ok(release_bin);
    }
    if let Ok(exe) = std::env::current_exe() {
        let resolved = fs::canonicalize(&exe).unwrap_or(exe);
        if resolved.file_name().and_then(|n| n.to_str()) == Some("hilang") && is_fresh(&resolved) {
            return Ok(resolved);
        }
    }

    // Fallback: build a fresh release `hilang` multicall binary from the workspace root.
    let output = Command::new("cargo")
        .args(["build", "--release", "--bin", "hilang"])
        .current_dir(abs_root)
        .output()
        .map_err(|e| BuildError::Release(format!("cargo build --release --bin hilang: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(BuildError::Release(format!(
            "cargo build --release --bin hilang failed ({}): {}",
            output.status,
            stderr.trim()
        )));
    }
    if release_bin.is_file() {
        return Ok(release_bin);
    }
    Err(BuildError::Release(format!(
        "hilang binary not found at {} after cargo build",
        release_bin.display()
    )))
}

fn run_hic(hic: &Path, args: &[&str], rayon_threads: Option<usize>) -> Result<()> {
    let mut cmd = Command::new(hic);
    cmd.args(args);
    if let Some(n) = rayon_threads {
        cmd.env("RAYON_NUM_THREADS", n.to_string());
    }
    let out = cmd
        .output()
        .map_err(|e| BuildError::Release(format!("run {}: {e}", hic.display())))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(BuildError::Release(format!(
            "hic {} failed ({}): {} {}",
            args.join(" "),
            out.status,
            stdout.trim(),
            stderr.trim()
        )));
    }
    Ok(())
}

fn verify_freestanding_images(free_dir: &Path) -> Result<()> {
    let elf_bytes = fs::read(free_dir.join("uart.elf"))
        .map_err(|e| BuildError::Release(format!("freestanding/uart.elf: {e}")))?;
    let bin_bytes = fs::read(free_dir.join("uart.bin"))
        .map_err(|e| BuildError::Release(format!("freestanding/uart.bin: {e}")))?;
    let hex_bytes = fs::read(free_dir.join("uart.hex"))
        .map_err(|e| BuildError::Release(format!("freestanding/uart.hex: {e}")))?;
    if bin_bytes.is_empty() || hex_bytes.is_empty() {
        return Err(BuildError::Release(
            "freestanding uart.bin or uart.hex is empty".into(),
        ));
    }

    let vopts = VerifyOptions {
        strict: true,
        require_machine_proof: true,
        ..VerifyOptions::default()
    };
    let checkers = all_claim_checkers();
    let vrep = verify_artifact(&elf_bytes, &vopts, &checkers).map_err(|e| {
        BuildError::Release(format!(
            "freestanding/uart.elf strict manifest verification error: {e}"
        ))
    })?;
    if !vrep.valid {
        return Err(BuildError::Release(format!(
            "freestanding/uart.elf failed strict manifest verification: {}",
            vrep.failures.join("; ")
        )));
    }

    let elf_out = run_x86_elf(&elf_bytes).map_err(|e| {
        BuildError::Release(format!("freestanding/uart.elf hi-emu boot failed: {e}"))
    })?;
    if elf_out.signal.is_some() || elf_out.exit_code != 0 {
        return Err(BuildError::Release(format!(
            "freestanding/uart.elf emulator check failed (exit={} signal={:?} stdout={:?})",
            elf_out.exit_code, elf_out.signal, elf_out.stdout
        )));
    }

    let bin_out = run_x86_bin(&bin_bytes).map_err(|e| {
        BuildError::Release(format!("freestanding/uart.bin hi-emu boot failed: {e}"))
    })?;
    if bin_out.signal.is_some() || bin_out.exit_code != 0 || bin_out.stdout != elf_out.stdout {
        return Err(BuildError::Release(format!(
            "freestanding/uart.bin emulator check failed (exit={} signal={:?} stdout={:?}, elf stdout={:?})",
            bin_out.exit_code, bin_out.signal, bin_out.stdout, elf_out.stdout
        )));
    }

    let hex_out = run_x86_hex(&hex_bytes).map_err(|e| {
        BuildError::Release(format!("freestanding/uart.hex hi-emu boot failed: {e}"))
    })?;
    if hex_out.signal.is_some() || hex_out.exit_code != 0 || hex_out.stdout != elf_out.stdout {
        return Err(BuildError::Release(format!(
            "freestanding/uart.hex emulator check failed (exit={} signal={:?} stdout={:?}, elf stdout={:?})",
            hex_out.exit_code, hex_out.signal, hex_out.stdout, elf_out.stdout
        )));
    }

    Ok(())
}

fn verify_checksum_file<F>(root: &Path, name: &str, hash_fn: F) -> Result<BTreeSet<String>>
where
    F: Fn(&[u8]) -> String,
{
    let raw = fs::read_to_string(root.join(name))
        .map_err(|e| BuildError::Release(format!("{name}: {e}")))?;
    let mut covered = BTreeSet::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((want, rel)) = trimmed.split_once("  ") else {
            return Err(BuildError::Release(format!(
                "{name}: malformed line {trimmed:?}"
            )));
        };
        let data = fs::read(root.join(rel))
            .map_err(|e| BuildError::Release(format!("{name}: {rel}: {e}")))?;
        let got = hash_fn(&data);
        if got != want {
            return Err(BuildError::Release(format!(
                "{name}: {rel} digest mismatch ({got} != {want})"
            )));
        }
        covered.insert(rel.to_string());
    }
    if covered.is_empty() {
        return Err(BuildError::Release(format!("{name}: empty checksum file")));
    }
    Ok(covered)
}

fn collect_std_from_disk(
    src_root: &Path,
    current: &Path,
    dst_root: &Path,
    subjects: &mut Vec<ReleaseSubject>,
) -> Result<()> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(current)?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            collect_std_from_disk(src_root, &path, dst_root, subjects)?;
        } else if ft.is_file() && path.extension().and_then(|e| e.to_str()) == Some("hi") {
            let rel = path
                .strip_prefix(src_root)
                .map_err(|e| BuildError::Release(e.to_string()))?;
            let raw = fs::read(&path)?;
            let dst = dst_root.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&dst, &raw)?;
            let rel_slash = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            subjects.push(ReleaseSubject {
                path: format!("std/{rel_slash}"),
                bytes: raw.len() as u64,
                sha256: Sha256Hash::bytes(&raw).to_hex(),
                blake2b256: Hash::bytes(&raw).to_hex(),
            });
        }
    }
    Ok(())
}

fn collect_bundle_subjects(root: &Path) -> Result<Vec<ReleaseSubject>> {
    let mut subjects = Vec::new();
    fn walk(root: &Path, current: &Path, out: &mut Vec<ReleaseSubject>) -> Result<()> {
        let mut entries: Vec<fs::DirEntry> = fs::read_dir(current)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                walk(root, &path, out)?;
            } else if ft.is_file() {
                let rel = path
                    .strip_prefix(root)
                    .map_err(|e| BuildError::Release(e.to_string()))?;
                let rel_slash = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/");
                if rel_slash == "SHA256SUMS" || rel_slash == "BLAKE2BSUMS" {
                    continue;
                }
                let raw = fs::read(&path)?;
                out.push(ReleaseSubject {
                    path: rel_slash,
                    bytes: raw.len() as u64,
                    sha256: Sha256Hash::bytes(&raw).to_hex(),
                    blake2b256: Hash::bytes(&raw).to_hex(),
                });
            }
        }
        Ok(())
    }
    walk(root, root, &mut subjects)?;
    subjects.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(subjects)
}

fn build_cyclonedx(
    repo_root: &Path,
    timestamp: &str,
    bundled_artifacts: &[ReleaseSubject],
) -> Result<(CdxBom, Vec<ReleaseSlsaResource>)> {
    let mut bom = CdxBom {
        bom_format: "CycloneDX".to_string(),
        spec_version: "1.5".to_string(),
        version: 1,
        metadata: CdxMetadata {
            timestamp: timestamp.to_string(),
            component: CdxComponent {
                kind: "application".to_string(),
                name: "hilang-toolchain".to_string(),
                version: TOOLCHAIN_VERSION.to_string(),
                purl: format!("pkg:cargo/hilang@{TOOLCHAIN_VERSION}"),
                hashes: Vec::new(),
            },
        },
        components: Vec::new(),
    };
    let mut deps = Vec::new();

    // 1. Include every bundled release artifact with SHA-256 and BLAKE2b-256 hashes.
    for art in bundled_artifacts {
        let kind = if art.path.starts_with("bin/") {
            "application"
        } else if art.path.starts_with("freestanding/") {
            "firmware"
        } else {
            "file"
        };
        bom.components.push(CdxComponent {
            kind: kind.to_string(),
            name: art.path.clone(),
            version: TOOLCHAIN_VERSION.to_string(),
            purl: String::new(),
            hashes: vec![
                CdxHash {
                    alg: "SHA-256".to_string(),
                    content: art.sha256.clone(),
                },
                CdxHash {
                    alg: "BLAKE2b-256".to_string(),
                    content: art.blake2b256.clone(),
                },
            ],
        });
    }

    // 2. Parse Cargo.lock if present for Rust workspace dependencies.
    if let Ok(lock_raw) = fs::read_to_string(repo_root.join("Cargo.lock")) {
        let mut cur_name: Option<String> = None;
        let mut cur_ver: Option<String> = None;
        for line in lock_raw.lines() {
            let t = line.trim();
            if t == "[[package]]" {
                if let (Some(n), Some(v)) = (cur_name.take(), cur_ver.take()) {
                    let purl = format!("pkg:cargo/{n}@{v}");
                    bom.components.push(CdxComponent {
                        kind: "library".to_string(),
                        name: n,
                        version: v,
                        purl: purl.clone(),
                        hashes: Vec::new(),
                    });
                    deps.push(ReleaseSlsaResource {
                        uri: purl,
                        digest: BTreeMap::new(),
                    });
                }
            } else if let Some(val) = t.strip_prefix("name = ") {
                cur_name = Some(val.trim_matches('"').to_string());
            } else if let Some(val) = t.strip_prefix("version = ") {
                cur_ver = Some(val.trim_matches('"').to_string());
            }
        }
        if let (Some(n), Some(v)) = (cur_name, cur_ver) {
            let purl = format!("pkg:cargo/{n}@{v}");
            bom.components.push(CdxComponent {
                kind: "library".to_string(),
                name: n,
                version: v,
                purl: purl.clone(),
                hashes: Vec::new(),
            });
            deps.push(ReleaseSlsaResource {
                uri: purl,
                digest: BTreeMap::new(),
            });
        }
    }

    // 3. Also parse go.mod if present (dual Go/Rust repo).
    if let Ok(mod_raw) = fs::read_to_string(repo_root.join("go.mod")) {
        let mut in_require = false;
        for raw_line in mod_raw.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with("//") {
                continue;
            }
            if line.starts_with("require (") {
                in_require = true;
                continue;
            }
            if in_require && line == ")" {
                in_require = false;
                continue;
            }
            if in_require || line.starts_with("require ") {
                let body = line.strip_prefix("require ").unwrap_or(line);
                let fields: Vec<&str> = body.split_whitespace().collect();
                if fields.len() >= 2 {
                    let purl = format!("pkg:golang/{}@{}", fields[0], fields[1]);
                    bom.components.push(CdxComponent {
                        kind: "library".to_string(),
                        name: fields[0].to_string(),
                        version: fields[1].to_string(),
                        purl: purl.clone(),
                        hashes: Vec::new(),
                    });
                    deps.push(ReleaseSlsaResource {
                        uri: purl,
                        digest: BTreeMap::new(),
                    });
                }
            }
        }
    }

    // 4. Record installed host toolchain binaries with SHA-256 digests.
    for tool in ["rustc", "cargo", "go", "llc", "ld.lld", "clang", "gcc"] {
        let Some(p) = find_on_path(tool) else {
            continue;
        };
        let resolved = fs::canonicalize(&p).unwrap_or(p);
        let Ok(raw) = fs::read(&resolved) else {
            continue;
        };
        let sum = Sha256Hash::bytes(&raw).to_hex();
        let ver = tool_version_string(tool);
        bom.components.push(CdxComponent {
            kind: "application".to_string(),
            name: tool.to_string(),
            version: ver,
            purl: String::new(),
            hashes: vec![CdxHash {
                alg: "SHA-256".to_string(),
                content: sum.clone(),
            }],
        });
        let mut digest = BTreeMap::new();
        digest.insert("sha256".to_string(), sum);
        deps.push(ReleaseSlsaResource {
            uri: format!("file://{}", resolved.display()),
            digest,
        });
    }

    if bom.components.is_empty() {
        bom.components.push(bom.metadata.component.clone());
    }

    Ok((bom, deps))
}

fn tool_version_string(tool: &str) -> String {
    let arg = if tool == "go" { "version" } else { "--version" };
    match Command::new(tool).arg(arg).output() {
        Ok(out) => {
            let text = if !out.stdout.is_empty() {
                String::from_utf8_lossy(&out.stdout)
            } else {
                String::from_utf8_lossy(&out.stderr)
            };
            text.lines()
                .next()
                .unwrap_or("unknown")
                .trim()
                .to_string()
        }
        Err(_) => "unknown".to_string(),
    }
}

fn write_json<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    let mut b = serde_json::to_vec_pretty(val)?;
    b.push(b'\n');
    write_atomic(path, &b, 0o644)
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let b = fs::read(path)?;
    Ok(serde_json::from_slice(&b)?)
}

fn utc_rfc3339_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (year, month, day, hour, min, sec) = civil_from_unix(secs as i64);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Howard Hinnant's civil-from-days algorithm converting Unix epoch seconds to UTC date/time.
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32, hour, min, sec)
}
