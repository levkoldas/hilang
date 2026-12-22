//! GNU/LLVM/BSD `ar(1)` static library reader and deterministic fixpoint
//! archive member selection (`select_members`).

use std::collections::{BTreeSet, HashSet};

use crate::error::CodegenError;
use crate::link::{LinkObject, SymSection};

/// Decoded static library (`ar(1)` archive).
#[derive(Debug, Clone)]
pub struct Archive {
    pub name: String,
    pub members: Vec<LinkObject>,
}

/// Reports whether `data` starts with the standard `ar(1)` magic header.
#[must_use]
pub fn is_archive(data: &[u8]) -> bool {
    data.starts_with(b"!<arch>\n")
}

/// Decodes a static archive (`.a`), skipping symbol index entries (`/` / `/SYM64/` /
/// `__.SYMDEF`) and resolving GNU long filenames (`//`) and BSD `#1/<len>` names.
pub fn read_archive(name: &str, data: &[u8]) -> Result<Archive, CodegenError> {
    if data.starts_with(b"!<thin>\n") {
        return Err(CodegenError::link(format!(
            "{name}: thin archives name their members' files; pass the objects themselves"
        )));
    }
    if !is_archive(data) {
        return Err(CodegenError::link(format!("{name}: not an ar archive")));
    }

    let mut members = Vec::new();
    let mut long_names: &[u8] = &[];
    let mut off = 8usize;

    while off < data.len() {
        if off + 60 > data.len() {
            return Err(CodegenError::link(format!(
                "{name}: truncated member header at {off:#x}"
            )));
        }
        let hdr = &data[off..off + 60];
        if hdr[58] != b'`' || hdr[59] != b'\n' {
            return Err(CodegenError::link(format!(
                "{name}: malformed member header at {off:#x}"
            )));
        }
        let size_str = std::str::from_utf8(&hdr[48..58])
            .map_err(|_| CodegenError::link(format!("{name}: invalid member size at {off:#x}")))?;
        let size: usize = size_str
            .trim()
            .parse()
            .map_err(|_| CodegenError::link(format!("{name}: bad member size at {off:#x}")))?;
        let body_start = off + 60;
        let body_end = body_start
            .checked_add(size)
            .ok_or_else(|| CodegenError::link(format!("{name}: member size overflow at {off:#x}")))?;
        if body_end > data.len() {
            return Err(CodegenError::link(format!(
                "{name}: member size exceeds archive at {off:#x}"
            )));
        }
        let mut body = &data[body_start..body_end];
        let raw_name = std::str::from_utf8(&hdr[..16])
            .unwrap_or("")
            .trim_end_matches(' ');
        // Members are 2-byte aligned inside ar archives.
        off = body_end + (size & 1);

        if matches!(
            raw_name,
            "/" | "/SYM64/" | "__.SYMDEF" | "__.SYMDEF SORTED"
        ) {
            continue;
        }
        if raw_name == "//" {
            long_names = body;
            continue;
        }

        let member_name: String = if let Some(rest) = raw_name.strip_prefix("#1/") {
            // BSD extended member name stored at the start of body.
            let name_len: usize = rest.trim().parse().map_err(|_| {
                CodegenError::link(format!("{name}: bad BSD long member name {raw_name:?}"))
            })?;
            if name_len > body.len() {
                return Err(CodegenError::link(format!(
                    "{name}: truncated BSD long member name {raw_name:?}"
                )));
            }
            let s = std::str::from_utf8(&body[..name_len])
                .unwrap_or("")
                .trim_end_matches('\0')
                .to_owned();
            body = &body[name_len..];
            s
        } else if let Some(rest) = raw_name.strip_prefix('/') {
            let at: usize = rest.parse().map_err(|_| {
                CodegenError::link(format!("{name}: bad long member name {raw_name:?}"))
            })?;
            if at >= long_names.len() {
                return Err(CodegenError::link(format!(
                    "{name}: long member name offset {at} out of bounds"
                )));
            }
            let slice = &long_names[at..];
            let end = slice
                .iter()
                .position(|&b| b == b'\n')
                .unwrap_or(slice.len());
            let entry = std::str::from_utf8(&slice[..end]).unwrap_or("");
            entry.trim_end_matches('/').to_owned()
        } else {
            raw_name.trim_end_matches('/').to_owned()
        };

        if !body.starts_with(b"\x7fELF") {
            continue;
        }
        let full_name = format!("{name}({member_name})");
        let obj = LinkObject::read_elf(&full_name, body)?;
        members.push(obj);
    }

    Ok(Archive {
        name: name.to_owned(),
        members,
    })
}

/// Reports whether `obj` provides a global non-common definition of `name`.
fn defines_symbol(obj: &LinkObject, name: &str) -> bool {
    for sym in &obj.symbols {
        if !sym.global || sym.name != name {
            continue;
        }
        match sym.section {
            SymSection::Undef => continue,
            SymSection::Abs => return true,
            SymSection::Section(si) => {
                let sec_name = obj.sections.get(si).map_or("", |s| s.name.as_str());
                if !sec_name.starts_with(".bss.common.") {
                    return true;
                }
            }
        }
    }
    false
}

/// Appends to `objs` every archive member needed to satisfy strong undefined
/// references, iterating to a deterministic fixpoint (mold/lld semantics).
pub fn select_members(mut objs: Vec<LinkObject>, archives: &[Archive]) -> Vec<LinkObject> {
    if archives.is_empty() {
        return objs;
    }

    let mut defined: HashSet<String> = HashSet::new();
    let mut undefined: BTreeSet<String> = BTreeSet::new();

    let note = |obj: &LinkObject,
                defined: &mut HashSet<String>,
                undefined: &mut BTreeSet<String>| {
        for sym in &obj.symbols {
            if !sym.global || sym.name.is_empty() {
                continue;
            }
            if sym.section != SymSection::Undef {
                defined.insert(sym.name.clone());
            } else if !sym.weak {
                undefined.insert(sym.name.clone());
            }
        }
    };

    for obj in &objs {
        note(obj, &mut defined, &mut undefined);
    }

    let mut loaded: Vec<Vec<bool>> = archives
        .iter()
        .map(|a| vec![false; a.members.len()])
        .collect();

    loop {
        let mut changed = false;
        for (ai, archive) in archives.iter().enumerate() {
            for (mi, member) in archive.members.iter().enumerate() {
                if loaded[ai][mi] {
                    continue;
                }
                let needed = undefined
                    .iter()
                    .any(|name| !defined.contains(name) && defines_symbol(member, name));
                if needed {
                    loaded[ai][mi] = true;
                    changed = true;
                    note(member, &mut defined, &mut undefined);
                    objs.push(member.clone());
                }
            }
        }
        if !changed {
            break;
        }
    }

    objs
}
