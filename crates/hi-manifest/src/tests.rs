use std::collections::BTreeMap;

use hi_base::{IrKind, Mult, Span};
use hi_cert::{CertError, CheckerMap, Claim, ReflCert, claim_checker};
use hi_hash::{CborValue, Hash};
use hi_kernel::ast::{Binding, Decl, ModuleData, Term, TermKind};
use hi_kernel::encode_module_data;
use object::write::{Object as ObjWriter, SectionId, StandardSection, Symbol, SymbolSection};
use object::{Architecture, BinaryFormat, Endianness, SectionKind, SymbolFlags, SymbolKind, SymbolScope};
use wasm_encoder::{
    CodeSection, CompositeInnerType as EncCompositeInnerType, CompositeType as EncCompositeType,
    CustomSection, FieldType, Function, FunctionSection, Instruction, Module as WasmModule,
    RefType as EncRefType, StorageType, StructType, SubType as EncSubType, TypeSection,
    ValType as EncValType,
};

use crate::*;

// ============================================================================
// Test Fixture Helpers (Valid CORE Modules, ELF64 Builders, Wasm Builders)
// ============================================================================

/// Builds a real, minimal `hi_kernel`-admitted CORE module containing `fn id(x: Int) -> Int = x`.
fn sample_admitted_core_bytes(source: Hash, fn_name: &str) -> Vec<u8> {
    let int_ty = Term {
        kind: TermKind::Con,
        name: "Int".to_owned(),
        ..Term::default()
    };
    let md = ModuleData {
        version: 1,
        source,
        decls: vec![Decl {
            kind: "fn".to_owned(),
            name: fn_name.to_owned(),
            span: Span::ZERO,
            params: vec![Binding {
                name: "x".to_owned(),
                ty: Some(Box::new(int_ty.clone())),
                mult: Mult::Unrestricted,
                ..Binding::default()
            }],
            result: Some(Box::new(int_ty)),
            body: Some(Box::new(Term {
                kind: TermKind::Var,
                name: "x".to_owned(),
                ..Term::default()
            })),
            ..Decl::default()
        }],
        ..ModuleData::default()
    };
    let bytes = encode_module_data(&md);
    // Sanity check that hi_kernel genuinely admits our test CORE module.
    let module = hi_base::Module::new(IrKind::Core, bytes.clone());
    hi_kernel::check(&module).expect("sample CORE module must be admitted by hi-kernel");
    bytes
}

/// Default x86-64 `.text` payload used in synthetic ELF fixtures: `mov eax, 42; ret`.
const SAMPLE_ELF_TEXT: &[u8] = &[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3];

/// Canonical 17-byte `HILVG1` proof (`const 42 == const 42`) accepted by `hi-vg` / `hi-cert`.
fn sample_valid_mvg_proof() -> Vec<u8> {
    let mut out = b"HILVG1".to_vec();
    out.push(1); // 1 node
    out.push(5); // op_len = 5
    out.extend_from_slice(b"const");
    out.push(42); // imm = 42
    out.push(0); // text_len = 0
    out.push(0); // kids_len = 0
    out.push(0); // root_a = 0
    out.push(0); // root_b = 0
    out
}

/// Builds a valid ELF64 relocatable object containing `.text`, `.note.hilang.manifest`,
/// optional `.note.gnu.build-id`, and optional extra symbols.
fn build_elf64_object(
    manifest_raw: Option<&[u8]>,
    build_id: Option<&[u8]>,
    include_text: bool,
    extra_symbols: &[&str],
) -> Vec<u8> {
    build_elf64_object_arch(
        Architecture::X86_64,
        manifest_raw,
        build_id,
        include_text.then_some(SAMPLE_ELF_TEXT),
        extra_symbols,
    )
}

fn build_elf64_object_arch(
    arch: Architecture,
    manifest_raw: Option<&[u8]>,
    build_id: Option<&[u8]>,
    text_bytes: Option<&[u8]>,
    extra_symbols: &[&str],
) -> Vec<u8> {
    let mut obj = ObjWriter::new(BinaryFormat::Elf, arch, Endianness::Little);

    let text_sec: SectionId = obj.section_id(StandardSection::Text);
    let text_len = text_bytes.map_or(0, |b| {
        obj.append_section_data(text_sec, b, 16);
        b.len() as u64
    });

    for &sym_name in extra_symbols {
        obj.add_symbol(Symbol {
            name: sym_name.as_bytes().to_vec(),
            value: 0,
            size: text_len,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
    }

    if let Some(raw) = manifest_raw {
        let note = encode_elf_note_le(ELF_NOTE_NAME, ELF_NOTE_TYPE, raw);
        let sec = obj.add_section(vec![], ELF_MANIFEST_SECTION.as_bytes().to_vec(), SectionKind::Note);
        obj.append_section_data(sec, &note, 4);
    }

    if let Some(bid) = build_id {
        let note = encode_elf_note_le(ELF_BUILD_ID_NAME, ELF_BUILD_ID_TYPE, bid);
        let sec = obj.add_section(vec![], ELF_BUILD_ID_SECTION.as_bytes().to_vec(), SectionKind::Note);
        obj.append_section_data(sec, &note, 4);
    }

    obj.write().expect("object ELF64 write")
}

/// Builds a realistic linked ELF64 `ET_DYN` executable with `.text`, optional
/// `.symtab` function entries, `.note.hilang.manifest`, optional
/// `.note.gnu.build-id`, and optional `.note.gnu.property` CET flags.
fn build_linked_elf64_exe(
    e_machine: object::elf::Machine,
    text: &[u8],
    funcs: &[(&str, u64, u64)],
    manifest_raw: &[u8],
    build_id: Option<&[u8]>,
    gnu_property_cet_flags: Option<u32>,
) -> Vec<u8> {
    use object::elf;

    let text_vaddr: u64 = 0x1000;

    // Build section payloads.
    let manifest_note = encode_elf_note_le(ELF_NOTE_NAME, ELF_NOTE_TYPE, manifest_raw);
    let bid_note = build_id.map(|b| encode_elf_note_le(ELF_BUILD_ID_NAME, ELF_BUILD_ID_TYPE, b));
    let prop_note = gnu_property_cet_flags.map(|cet| {
        let mut desc = Vec::new();
        desc.extend_from_slice(&0xc000_0002u32.to_le_bytes()); // GNU_PROPERTY_X86_FEATURE_1_AND
        desc.extend_from_slice(&4u32.to_le_bytes());
        desc.extend_from_slice(&cet.to_le_bytes());
        desc.extend_from_slice(&0u32.to_le_bytes());
        encode_elf_note_le("GNU", 5, &desc)
    });

    // Build .strtab + .symtab if `funcs` is non-empty.
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24]; // STN_UNDEF
    for &(name, rel_off, size) in funcs {
        let name_off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let mut sym = [0u8; 24];
        sym[0..4].copy_from_slice(&name_off.to_le_bytes());
        sym[4] = (elf::STB_GLOBAL.0 << 4) | elf::STT_FUNC.0;
        sym[5] = 0;
        sym[6..8].copy_from_slice(&1u16.to_le_bytes()); // section 1 = .text
        sym[8..16].copy_from_slice(&(text_vaddr + rel_off).to_le_bytes());
        sym[16..24].copy_from_slice(&size.to_le_bytes());
        symtab.extend_from_slice(&sym);
    }

    struct SecDef<'a> {
        name: &'a str,
        sh_type: u32,
        sh_flags: u64,
        sh_addr: u64,
        sh_link: u32,
        sh_info: u32,
        sh_addralign: u64,
        sh_entsize: u64,
        data: Vec<u8>,
    }

    let mut secs: Vec<SecDef<'_>> = Vec::new();
    // Section 1: .text
    secs.push(SecDef {
        name: ".text",
        sh_type: elf::SHT_PROGBITS.0,
        sh_flags: (elf::SHF_ALLOC | elf::SHF_EXECINSTR).0,
        sh_addr: text_vaddr,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 16,
        sh_entsize: 0,
        data: text.to_vec(),
    });
    // Section 2: .note.hilang.manifest
    secs.push(SecDef {
        name: ELF_MANIFEST_SECTION,
        sh_type: elf::SHT_NOTE.0,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 4,
        sh_entsize: 0,
        data: manifest_note,
    });
    if let Some(bid) = bid_note {
        secs.push(SecDef {
            name: ELF_BUILD_ID_SECTION,
            sh_type: elf::SHT_NOTE.0,
            sh_flags: elf::SHF_ALLOC.0,
            sh_addr: 0x2000,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 4,
            sh_entsize: 0,
            data: bid,
        });
    }
    if let Some(prop) = prop_note {
        secs.push(SecDef {
            name: ".note.gnu.property",
            sh_type: elf::SHT_NOTE.0,
            sh_flags: elf::SHF_ALLOC.0,
            sh_addr: 0x2100,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 0,
            data: prop,
        });
    }
    if !funcs.is_empty() {
        let strtab_idx = (secs.len() + 2) as u32; // +1 for SHT_NULL, +1 for .symtab itself
        secs.push(SecDef {
            name: ".symtab",
            sh_type: elf::SHT_SYMTAB.0,
            sh_flags: 0,
            sh_addr: 0,
            sh_link: strtab_idx,
            sh_info: 1,
            sh_addralign: 8,
            sh_entsize: 24,
            data: symtab,
        });
        secs.push(SecDef {
            name: ".strtab",
            sh_type: elf::SHT_STRTAB.0,
            sh_flags: 0,
            sh_addr: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
            data: strtab,
        });
    }

    let mut shstrtab = vec![0u8];
    let mut name_offsets = Vec::with_capacity(secs.len() + 1);
    for s in &secs {
        name_offsets.push(shstrtab.len() as u32);
        shstrtab.extend_from_slice(s.name.as_bytes());
        shstrtab.push(0);
    }
    let shstr_name_off = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");
    name_offsets.push(shstr_name_off);
    let shstrndx = (secs.len() + 1) as u16;
    secs.push(SecDef {
        name: ".shstrtab",
        sh_type: elf::SHT_STRTAB.0,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
        data: shstrtab,
    });

    // Layout: Ehdr (64) + 1 Phdr (56) -> section data -> section headers.
    let mut out = vec![0u8; 64 + 56];
    let mut sec_offsets = Vec::with_capacity(secs.len());
    for s in &secs {
        let align = s.sh_addralign.max(1) as usize;
        while !out.len().is_multiple_of(align) {
            out.push(0);
        }
        sec_offsets.push(out.len() as u64);
        out.extend_from_slice(&s.data);
    }
    while !out.len().is_multiple_of(8) {
        out.push(0);
    }
    let shoff = out.len() as u64;
    let shnum = (secs.len() + 1) as u16;

    // Write SHT_NULL header (64 bytes).
    out.extend_from_slice(&[0u8; 64]);
    for (i, s) in secs.iter().enumerate() {
        let mut sh = [0u8; 64];
        sh[0..4].copy_from_slice(&name_offsets[i].to_le_bytes());
        sh[4..8].copy_from_slice(&s.sh_type.to_le_bytes());
        sh[8..16].copy_from_slice(&s.sh_flags.to_le_bytes());
        sh[16..24].copy_from_slice(&s.sh_addr.to_le_bytes());
        sh[24..32].copy_from_slice(&sec_offsets[i].to_le_bytes());
        sh[32..40].copy_from_slice(&(s.data.len() as u64).to_le_bytes());
        sh[40..44].copy_from_slice(&s.sh_link.to_le_bytes());
        sh[44..48].copy_from_slice(&s.sh_info.to_le_bytes());
        sh[48..56].copy_from_slice(&s.sh_addralign.to_le_bytes());
        sh[56..64].copy_from_slice(&s.sh_entsize.to_le_bytes());
        out.extend_from_slice(&sh);
    }

    // Write Elf64_Ehdr.
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = elf::ELFCLASS64.0;
    out[5] = elf::ELFDATA2LSB.0;
    out[6] = elf::EV_CURRENT.0;
    out[16..18].copy_from_slice(&elf::ET_DYN.0.to_le_bytes());
    out[18..20].copy_from_slice(&e_machine.0.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..32].copy_from_slice(&text_vaddr.to_le_bytes());
    out[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    out[40..48].copy_from_slice(&shoff.to_le_bytes()); // e_shoff
    out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    out[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out[60..62].copy_from_slice(&shnum.to_le_bytes()); // e_shnum
    out[62..64].copy_from_slice(&shstrndx.to_le_bytes()); // e_shstrndx

    // Write 1 PT_LOAD for .text.
    let ph = &mut out[64..120];
    ph[0..4].copy_from_slice(&elf::PT_LOAD.0.to_le_bytes());
    ph[4..8].copy_from_slice(&(elf::PF_R | elf::PF_X).0.to_le_bytes());
    ph[8..16].copy_from_slice(&sec_offsets[0].to_le_bytes());
    ph[16..24].copy_from_slice(&text_vaddr.to_le_bytes());
    ph[24..32].copy_from_slice(&text_vaddr.to_le_bytes());
    ph[32..40].copy_from_slice(&(text.len() as u64).to_le_bytes());
    ph[40..48].copy_from_slice(&(text.len() as u64).to_le_bytes());
    ph[48..56].copy_from_slice(&0x1000u64.to_le_bytes());

    out
}

/// Builds a minimal static PIE ELF64 executable with explicit Program Headers
/// (`PT_LOAD` and optionally `PT_INTERP` or `PT_DYNAMIC` with/without `DT_NEEDED`).
fn build_elf64_with_phdrs(with_interp: bool, with_dynamic: bool, dt_needed: bool) -> Vec<u8> {
    use object::elf;

    // Layout:
    //   0x000..0x040: Elf64_Ehdr (64 bytes)
    //   0x040..     : Elf64_Phdr entries (56 bytes each)
    //   0x200..0x240: .text payload (6 bytes)
    //   0x240..0x260: interp string "/lib64/ld-linux-x86-64.so.2\0"
    //   0x280..0x2c0: dynamic table (3 Elf64_Dyn entries = 48 bytes)
    let mut phdrs: Vec<(u32, u64, u64)> = vec![(elf::PT_LOAD.0, 0x200, 0x40)];
    if with_interp {
        phdrs.push((elf::PT_INTERP.0, 0x240, 28));
    }
    if with_dynamic {
        phdrs.push((elf::PT_DYNAMIC.0, 0x280, 48));
    }

    let mut buf = vec![0u8; 0x300];
    // ELF64 header
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = elf::ELFCLASS64.0;
    buf[5] = elf::ELFDATA2LSB.0;
    buf[6] = elf::EV_CURRENT.0;
    buf[16..18].copy_from_slice(&elf::ET_DYN.0.to_le_bytes());
    buf[18..20].copy_from_slice(&elf::EM_X86_64.0.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
    buf[24..32].copy_from_slice(&0x200u64.to_le_bytes()); // e_entry
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&(phdrs.len() as u16).to_le_bytes()); // e_phnum

    // Program headers
    for (i, &(p_type, p_off, p_sz)) in phdrs.iter().enumerate() {
        let base = 64 + i * 56;
        buf[base..base + 4].copy_from_slice(&p_type.to_le_bytes());
        buf[base + 4..base + 8].copy_from_slice(&(elf::PF_R | elf::PF_X).0.to_le_bytes());
        buf[base + 8..base + 16].copy_from_slice(&p_off.to_le_bytes()); // p_offset
        buf[base + 16..base + 24].copy_from_slice(&p_off.to_le_bytes()); // p_vaddr
        buf[base + 24..base + 32].copy_from_slice(&p_off.to_le_bytes()); // p_paddr
        buf[base + 32..base + 40].copy_from_slice(&p_sz.to_le_bytes()); // p_filesz
        buf[base + 40..base + 48].copy_from_slice(&p_sz.to_le_bytes()); // p_memsz
        buf[base + 48..base + 56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align
    }

    // Code bytes
    buf[0x200..0x206].copy_from_slice(&[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3]);

    // Interp string
    let interp = b"/lib64/ld-linux-x86-64.so.2\0";
    buf[0x240..0x240 + interp.len()].copy_from_slice(interp);

    // Dynamic entries
    let dyn_base = 0x280;
    if dt_needed {
        // Entry 0: DT_NEEDED (tag = 1), d_val = 1
        buf[dyn_base..dyn_base + 8].copy_from_slice(&(elf::DT_NEEDED.0 as u64).to_le_bytes());
        buf[dyn_base + 8..dyn_base + 16].copy_from_slice(&1u64.to_le_bytes());
        // Entry 1: DT_NULL
        buf[dyn_base + 16..dyn_base + 24].copy_from_slice(&(elf::DT_NULL.0 as u64).to_le_bytes());
    } else {
        // Static PIE dynamic table with DT_RELA (no DT_NEEDED) + DT_NULL
        buf[dyn_base..dyn_base + 8].copy_from_slice(&(elf::DT_RELA.0 as u64).to_le_bytes());
        buf[dyn_base + 8..dyn_base + 16].copy_from_slice(&0u64.to_le_bytes());
        buf[dyn_base + 16..dyn_base + 24].copy_from_slice(&(elf::DT_NULL.0 as u64).to_le_bytes());
    }

    buf
}

/// Builds a clean Wasm32 binary using only `{I32, I64, F32, F64, V128}` types,
/// optionally appending a `hilang.manifest` custom section.
fn build_clean_wasm(manifest_raw: Option<&[u8]>) -> Vec<u8> {
    let mut module = WasmModule::new();

    let mut types = TypeSection::new();
    types.ty().function(
        [
            EncValType::I32,
            EncValType::I64,
            EncValType::F32,
            EncValType::F64,
            EncValType::V128,
        ],
        [EncValType::I32],
    );
    module.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    module.section(&funcs);

    let mut codes = CodeSection::new();
    let mut f = Function::new([]);
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::End);
    codes.function(&f);
    module.section(&codes);

    if let Some(raw) = manifest_raw {
        module.section(&CustomSection {
            name: std::borrow::Cow::Borrowed(WASM_MANIFEST_SECTION),
            data: std::borrow::Cow::Borrowed(raw),
        });
    }

    module.finish()
}

/// Builds a valid SLSA v1.1 provenance JSON matching `source`.
fn make_valid_provenance_json(source: Hash) -> Vec<u8> {
    let mut digest = BTreeMap::new();
    digest.insert(DIGEST_ALGORITHM.to_owned(), source.to_hex());
    let st = Statement {
        statement_type: STATEMENT_TYPE.to_owned(),
        subject: vec![],
        predicate_type: PREDICATE_TYPE.to_owned(),
        predicate: SlsaPredicate {
            build_definition: BuildDefinition {
                build_type: BUILD_TYPE.to_owned(),
                external_parameters: serde_json::Map::new(),
                internal_parameters: serde_json::Map::new(),
                resolved_dependencies: vec![ResourceDescriptor {
                    name: "main.hi".to_owned(),
                    digest,
                    content: None,
                }],
            },
            run_details: RunDetails {
                builder: Builder {
                    id: "https://hilang.dev/hibuild/builder/v1".to_owned(),
                },
                metadata: BuildMetadata {
                    invocation_id: "inv-001".to_owned(),
                },
                byproducts: vec![],
            },
        },
    };
    serde_json::to_vec(&st).expect("serialize provenance")
}

/// Helper to build a complete, valid compiled manifest + validation evidence
/// with real `hi_kernel`-admitted CORE, identity pass, kernel-readmitted pass,
/// strategy certificate, and backend `ReflCert`s.
fn build_complete_manifest_and_validation(
    source: Hash,
    target: &str,
    extra_backend_certs: Vec<(String, ReflCert)>,
    extra_payloads: Vec<Vec<u8>>,
    provenance: Option<Vec<u8>>,
    machine_validation: Option<String>,
) -> (Manifest, Validation) {
    let core_bytes = sample_admitted_core_bytes(source, "id");
    let core_hash = Hash::bytes(&core_bytes);

    let rewritten_bytes = sample_admitted_core_bytes(source, "id_opt");
    let rewritten_hash = Hash::bytes(&rewritten_bytes);

    // 1. Identity checked pass on CORE
    let e0 = Entry::certified(
        "typecheck",
        "checked",
        "identity",
        core_hash,
        core_hash,
        Hash::bytes(b"typecheck-ok"),
    );

    // 2. Kernel-readmitted rewrite pass on CORE
    let e1 = Entry::certified(
        "inline-core",
        "transformed",
        "kernel-readmitted",
        core_hash,
        rewritten_hash,
        Hash::bytes(b"inline-core-ok"),
    );

    // 3. Strategy certificate bound to registry chain [e0, e1]
    let basis = chain_digest(&[e0.clone(), e1.clone()]).expect("basis chain digest");
    let proposal = StrategyProposal {
        version: 1,
        source,
        basis,
        target: target.to_owned(),
        config: Hash::bytes(b"opt=3"),
        name: STRATEGY_LLVM_COMPATIBLE.to_owned(),
        rules: vec!["aegraph".to_owned(), "dce".to_owned()],
        hash: Hash::ZERO,
    }
    .with_computed_hash();
    let strat_cert = strategy_certificate(&proposal);
    let strat_hash = strat_cert.hash();
    let e_strat = Entry {
        pass: "strategy".to_owned(),
        status: "checked".to_owned(),
        reason: String::new(),
        relation: "validates".to_owned(),
        before: rewritten_hash,
        after: rewritten_hash,
        artifact: proposal.hash,
        hash: strat_hash,
        certificate: strat_cert,
    };

    let mut entries = vec![e0, e1, e_strat];
    let mut backend_certs = Vec::new();
    let mut payloads = BTreeMap::new();

    // Default backend pass using built-in "fold" claim ("add 2 3 5").
    let fold_payload = b"add 2 3 5".to_vec();
    let fold_hash = Hash::bytes(&fold_payload);
    payloads.insert(fold_hash, fold_payload);

    let mir_before = Hash::bytes(b"mir-before");
    let mir_after = Hash::bytes(b"mir-after");
    let default_refl = ReflCert {
        version: 1,
        function: Hash::bytes(b"id_opt"),
        pass: "law-egraph".to_owned(),
        before_ir: mir_before,
        after_ir: mir_after,
        precondition: Hash::bytes(b"pre"),
        claims: vec![Claim {
            relation: "fold".to_owned(),
            before: mir_before,
            after: mir_after,
            solver: Hash::ZERO,
            proof: fold_hash,
        }],
        solver_certificates: vec![],
    };
    let e_backend = Entry::certified(
        "law-egraph",
        "transformed",
        "backend",
        mir_before,
        mir_after,
        default_refl.hash(),
    );
    entries.push(e_backend);
    backend_certs.push(default_refl);

    // For ELF targets with no explicit extra STAGE_ENCODE proof provided, include
    // a real `machine-value-graph` claim bound to `SAMPLE_ELF_TEXT` so strict
    // machine-proof & ELF code-binding checks verify end-to-end.
    let has_explicit_encode = extra_backend_certs.iter().any(|(_, r)| {
        r.claims.iter().any(|c| {
            c.relation == "machine-value-graph"
                || c.relation == "decoded"
                || c.relation == "wasm-validated"
        })
    });
    if !target.starts_with("wasm") && !has_explicit_encode {
        let mvg_payload = sample_valid_mvg_proof();
        let mvg_hash = Hash::bytes(&mvg_payload);
        payloads.insert(mvg_hash, mvg_payload);
        let text_hash = Hash::bytes(SAMPLE_ELF_TEXT);
        let encode_refl = ReflCert {
            version: 1,
            function: Hash::bytes(b"id_opt"),
            pass: "copy-elide".to_owned(),
            before_ir: mir_after,
            after_ir: text_hash,
            precondition: Hash::ZERO,
            claims: vec![Claim {
                relation: "machine-value-graph".to_owned(),
                before: mir_after,
                after: text_hash,
                solver: Hash::ZERO,
                proof: mvg_hash,
            }],
            solver_certificates: vec![],
        };
        let e_enc = Entry::certified(
            "copy-elide",
            "transformed",
            "backend",
            mir_after,
            text_hash,
            encode_refl.hash(),
        );
        entries.push(e_enc);
        backend_certs.push(encode_refl);
    }

    for (pass_name, refl) in extra_backend_certs {
        let e = Entry::certified(
            pass_name,
            "transformed",
            "backend",
            refl.before_ir,
            refl.after_ir,
            refl.hash(),
        );
        entries.push(e);
        backend_certs.push(refl);
    }

    for p in extra_payloads {
        payloads.insert(Hash::bytes(&p), p);
    }

    let mut modules = BTreeMap::new();
    modules.insert(rewritten_hash, rewritten_bytes);

    let chain = chain_digest(&entries).expect("full chain digest");
    let pipe_refl = pipeline_certificate(source, core_hash, rewritten_hash, chain, &entries);
    let tv_hash = pipe_refl.hash();

    let validation = Validation {
        start: core_hash,
        entries: entries.clone(),
        backend: backend_certs,
        payloads,
        modules,
        core: core_bytes,
    };
    let packed_validation = pack_validation(&validation).expect("pack validation");

    let mut grades = BTreeMap::new();
    grades.insert("no_gc_rc".to_owned(), CborValue::Bool(true));
    grades.insert("zero_copy".to_owned(), CborValue::Bool(true));

    let manifest = Manifest {
        version: MANIFEST_VERSION,
        source,
        config: Hash::bytes(b"opt=3"),
        surf: Hash::bytes(b"surf"),
        core: core_hash,
        interface: Hash::bytes(b"iface"),
        final_hash: rewritten_hash,
        target: target.to_owned(),
        target_cpu: "x86-64-v3".to_owned(),
        emit: "elf".to_owned(),
        opt: 3,
        solver: "kernel".to_owned(),
        freestanding: false,
        image: false,
        pass_count: entries.len() as u64,
        pass_transformed: 2,
        pass_checked: 2,
        pass_domain: 0,
        pass_declined: 0,
        pass_unverified: 0,
        pass_order: Hash::bytes(b"order"),
        certificate_chain: chain,
        certificates: pipe_refl.solver_certificates,
        pass_diagnostics: vec![],
        domain_reports: BTreeMap::new(),
        translation_validation: tv_hash,
        validation: packed_validation,
        obligations: 0,
        proofs_erased: 0,
        strategy: STRATEGY_LLVM_COMPATIBLE.to_owned(),
        strategy_certificate: strat_hash,
        backend: "native".to_owned(),
        machine_validation,
        grades,
        provenance,
        backend_report: None,
        extra: BTreeMap::new(),
    };

    (manifest, validation)
}

// ============================================================================
// 1. Manifest Schema & Canonical CBOR Codec Tests
// ============================================================================

#[test]
fn manifest_cbor_roundtrip_and_extensible_fields() {
    let source = Hash::bytes(b"fn id(x: Int) -> Int = x");
    let (mut m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        vec![],
        vec![],
        Some(make_valid_provenance_json(source)),
        Some("proved".to_owned()),
    );
    m.extra.insert(
        "semantics".to_owned(),
        CborValue::Text("hilang-v2-canonical".to_owned()),
    );

    let encoded = encode_manifest(&m);
    let decoded = decode_manifest(&encoded).expect("decode canonical manifest");
    assert_eq!(decoded, m);
    assert_eq!(
        decoded.get_field("semantics"),
        Some(CborValue::Text("hilang-v2-canonical".to_owned()))
    );
    assert_eq!(
        decoded.get_field(KEY_TARGET),
        Some(CborValue::Text("x86_64-unknown-linux-gnu".to_owned()))
    );
    // Canonical re-encoding is byte-for-byte deterministic.
    assert_eq!(encode_manifest(&decoded), encoded);
}

#[test]
fn manifest_rejects_unsupported_version_and_non_canonical_cbor() {
    let mut m = Manifest {
        version: 99,
        target: "x86_64-unknown-linux-gnu".to_owned(),
        ..Manifest::default()
    };
    let raw = encode_manifest(&m);
    assert!(matches!(
        decode_manifest(&raw),
        Err(ManifestError::UnsupportedVersion(99))
    ));

    // Non-canonical map key ordering (long key before short key) must fail strict CBOR decode.
    m.version = 1;
    let non_canonical = b"\xa2\x67version\x01\x64core\x58\x20\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    assert!(matches!(
        decode_manifest(non_canonical),
        Err(ManifestError::Cbor(_))
    ));
}

// ============================================================================
// 2. FastCDC + Zstd Evidence Packing & Bomb Protection Tests
// ============================================================================

#[test]
fn fastcdc_zstd_roundtrip_and_chunk_deduplication() {
    // Deterministic PRNG filling 1 MiB of synthetic CORE data.
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut core = vec![0u8; 1 << 20];
    for b in &mut core {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *b = (state & 0xff) as u8;
    }

    // Localized mid-module edit shares almost all FastCDC chunks with `core`.
    let mut edited = core.clone();
    edited[500_000..500_030].copy_from_slice(b"a declaration the pass rewrote");

    let mut payload = b"payload header".to_vec();
    payload.extend_from_slice(&core);

    let mut modules = BTreeMap::new();
    modules.insert(Hash::bytes(&edited), edited.clone());

    let mut payloads = BTreeMap::new();
    payloads.insert(Hash::bytes(&payload), payload.clone());
    payloads.insert(Hash::bytes(&[]), Vec::new());

    let v = Validation {
        start: Hash::bytes(&core),
        entries: vec![],
        backend: vec![],
        payloads: payloads.clone(),
        modules: modules.clone(),
        core: core.clone(),
    };

    let packed_struct = pack_validation_struct(&v).expect("pack struct");
    let distinct_bytes: u64 = packed_struct.chunks.iter().sum();
    assert!(
        distinct_bytes <= (core.len() as u64) + 4 * (CHUNK_MAX as u64),
        "FastCDC should deduplicate shared regions: {distinct_bytes} distinct bytes vs {} core bytes",
        core.len()
    );

    let wire = pack_validation(&v).expect("pack wire");
    let unpacked = unpack_validation(&wire).expect("unpack wire");
    assert_eq!(unpacked.core, core);
    assert_eq!(unpacked.modules, modules);
    assert_eq!(unpacked.payloads, payloads);
    assert_eq!(unpacked.start, v.start);
}

#[test]
fn fastcdc_zstd_rejects_decompression_bomb_and_malformed_packing() {
    // 1. Zstd decompression bomb: 256 KiB of zeros compresses to ~30 bytes,
    //    while PackedValidation claims only a single 64-byte chunk.
    let bomb_raw = vec![0u8; 256 * 1024];
    let bomb_zstd = zstd::bulk::compress(&bomb_raw, 3).expect("compress bomb");
    let bomb_packed = PackedValidation {
        start: Hash::ZERO,
        entries: vec![],
        backend: vec![],
        evidence: bomb_zstd,
        chunks: vec![64],
        core: vec![0],
        modules: vec![],
        payloads: vec![],
    };
    let err = unpack_validation_struct(&bomb_packed).unwrap_err();
    assert!(
        err.to_string().contains("bomb") || err.to_string().contains("exceeds"),
        "expected decompression bomb rejection, got: {err}"
    );

    // 2. Out-of-range chunk index rejected.
    let v = Validation {
        core: b"module".to_vec(),
        ..Validation::default()
    };
    let mut bad = pack_validation_struct(&v).unwrap();
    bad.modules = vec![vec![bad.chunks.len() as u64]];
    assert!(unpack_validation_struct(&bad).is_err());

    // 3. Evidence shorter than declared chunks rejected.
    let mut short = pack_validation_struct(&v).unwrap();
    short.chunks.push(7);
    assert!(unpack_validation_struct(&short).is_err());

    // 4. Chunk size > CHUNK_MAX or == 0 rejected.
    let mut huge_chunk = pack_validation_struct(&v).unwrap();
    huge_chunk.chunks = vec![(CHUNK_MAX as u64) + 1];
    assert!(unpack_validation_struct(&huge_chunk).is_err());
    huge_chunk.chunks = vec![0];
    assert!(unpack_validation_struct(&huge_chunk).is_err());

    // 5. Declared total > EVIDENCE_MAX rejected immediately without allocating.
    let over_limit_chunks = vec![CHUNK_MAX as u64; ((EVIDENCE_MAX / CHUNK_MAX as u64) + 1) as usize];
    let over_packed = PackedValidation {
        chunks: over_limit_chunks,
        ..PackedValidation::default()
    };
    let err = unpack_validation_struct(&over_packed).unwrap_err();
    assert!(err.to_string().contains("exceeds limit"), "got: {err}");
}

// ============================================================================
// 3. ELF & Wasm Extraction + Tampered Build-ID Rejection Tests
// ============================================================================

#[test]
fn elf_and_wasm_extraction_and_tampered_build_id_rejection() {
    let raw_manifest = b"canonical-manifest-bytes".to_vec();
    let valid_bid = Hash::bytes(&raw_manifest);

    // Valid ELF64 with matching build-id
    let elf_ok = build_elf64_object(Some(&raw_manifest), Some(valid_bid.as_bytes()), true, &["main"]);
    let extracted = extract_manifest(&elf_ok).expect("extract valid ELF64");
    assert_eq!(extracted.format, ArtifactFormat::Elf);
    assert_eq!(extracted.raw, raw_manifest);
    assert_eq!(extracted.build_id.as_deref(), Some(valid_bid.as_bytes().as_slice()));

    // Tampered ELF64 build-id rejected
    let mut bad_bid = *valid_bid.as_bytes();
    bad_bid[0] ^= 0xff;
    let elf_bad = build_elf64_object(Some(&raw_manifest), Some(&bad_bid), true, &["main"]);
    assert!(matches!(
        extract_manifest(&elf_bad),
        Err(ManifestError::BuildIdMismatch { .. })
    ));

    // Wasm32 extraction & strip_wasm_manifest round-trip
    let clean_wasm = build_clean_wasm(None);
    let wasm_with_manifest = build_clean_wasm(Some(&raw_manifest));
    let wasm_extracted = extract_manifest(&wasm_with_manifest).expect("extract Wasm");
    assert_eq!(wasm_extracted.format, ArtifactFormat::Wasm);
    assert_eq!(wasm_extracted.raw, raw_manifest);
    assert_eq!(wasm_extracted.build_id, None);

    let stripped = strip_wasm_manifest(&wasm_with_manifest).expect("strip wasm manifest");
    assert_eq!(stripped, clean_wasm, "stripped Wasm must match pre-manifest binary byte-for-byte");

    // Plain non-artifact bytes rejected
    assert!(matches!(
        extract_manifest(b"not an elf or wasm binary"),
        Err(ManifestError::UnsupportedFormat)
    ));
}

// ============================================================================
// 4. Axiom A13 No-GC/No-RC Binary Auditor Tests
// ============================================================================

#[test]
fn nogcrc_accepts_clean_static_pie_elf_and_clean_wasm() {
    let static_pie_no_dyn = build_elf64_with_phdrs(false, false, false);
    verify_no_gc_rc(&static_pie_no_dyn).expect("clean static PIE ELF without PT_DYNAMIC passes");

    let static_pie_dyn_no_needed = build_elf64_with_phdrs(false, true, false);
    verify_no_gc_rc(&static_pie_dyn_no_needed)
        .expect("static PIE ELF with PT_DYNAMIC and zero DT_NEEDED passes");

    let clean_obj = build_elf64_object(None, None, true, &["main", "hilang_compute", "sort_slice"]);
    verify_no_gc_rc(&clean_obj).expect("clean ELF object passes A13");

    let clean_wasm = build_clean_wasm(None);
    verify_no_gc_rc(&clean_wasm).expect("clean Wasm with numeric/SIMD types passes A13");
}

#[test]
fn nogcrc_rejects_pt_interp_dt_needed_and_forbidden_symbols() {
    let with_interp = build_elf64_with_phdrs(true, false, false);
    let err = verify_no_gc_rc(&with_interp).unwrap_err();
    assert!(matches!(err, ManifestError::AxiomA13(_)));
    assert!(err.to_string().contains("PT_INTERP"), "got: {err}");

    let with_needed = build_elf64_with_phdrs(false, true, true);
    let err = verify_no_gc_rc(&with_needed).unwrap_err();
    assert!(matches!(err, ManifestError::AxiomA13(_)));
    assert!(err.to_string().contains("DT_NEEDED"), "got: {err}");

    for sym in [
        "hi_gc_alloc",
        "GC_malloc",
        "boehm_init",
        "write_barrier_fast",
        "rc_inc",
        "rc_dec",
        "obj_refcount",
        "run_finalizer",
        "poll_safepoint",
        "runtime.gc",
    ] {
        let elf = build_elf64_object(None, None, true, &["main", sym]);
        let err = verify_no_gc_rc(&elf).unwrap_err();
        assert!(
            matches!(err, ManifestError::AxiomA13(_)),
            "symbol {sym} must fail Axiom A13 audit, got: {err}"
        );
    }
}

#[test]
fn nogcrc_rejects_wasmgc_struct_array_rec_and_ref_types() {
    // 1. WasmGC Struct type
    {
        let mut m = WasmModule::new();
        let mut types = TypeSection::new();
        types.ty().struct_([FieldType {
            element_type: StorageType::Val(EncValType::I32),
            mutable: false,
        }]);
        m.section(&types);
        let bytes = m.finish();
        let err = verify_no_gc_rc(&bytes).unwrap_err();
        assert!(matches!(err, ManifestError::AxiomA13(_)), "got: {err}");
    }

    // 2. WasmGC Array type
    {
        let mut m = WasmModule::new();
        let mut types = TypeSection::new();
        types.ty().array(&StorageType::Val(EncValType::I64), true);
        m.section(&types);
        let bytes = m.finish();
        let err = verify_no_gc_rc(&bytes).unwrap_err();
        assert!(matches!(err, ManifestError::AxiomA13(_)), "got: {err}");
    }

    // 3. Reference value type (externref) in Func signature
    {
        let mut m = WasmModule::new();
        let mut types = TypeSection::new();
        types
            .ty()
            .function([EncValType::Ref(EncRefType::EXTERNREF)], [EncValType::I32]);
        m.section(&types);
        let bytes = m.finish();
        let err = verify_no_gc_rc(&bytes).unwrap_err();
        assert!(matches!(err, ManifestError::AxiomA13(_)), "got: {err}");
    }

    // 4. Explicit WasmGC rec group
    {
        let mut m = WasmModule::new();
        let mut types = TypeSection::new();
        types.ty().rec([EncSubType {
            is_final: true,
            supertype_idx: None,
            composite_type: EncCompositeType {
                inner: EncCompositeInnerType::Struct(StructType {
                    fields: Box::new([]),
                }),
                shared: false,
                descriptor: None,
                describes: None,
            },
        }]);
        m.section(&types);
        let bytes = m.finish();
        let err = verify_no_gc_rc(&bytes).unwrap_err();
        assert!(matches!(err, ManifestError::AxiomA13(_)), "got: {err}");
    }
}

// ============================================================================
// 5. SLSA v1.1 Provenance & Strategy Verification Tests
// ============================================================================

#[test]
fn slsa_provenance_validation_accepts_valid_and_rejects_tampered() {
    let source = Hash::bytes(b"source-file");
    let valid_json = make_valid_provenance_json(source);
    verify_embedded_provenance(&valid_json, source).expect("valid provenance accepted");

    // Wrong source hash rejected
    let other_source = Hash::bytes(b"different-source");
    assert!(verify_embedded_provenance(&valid_json, other_source).is_err());

    // Non-empty subject rejected for embedded provenance
    let mut st: Statement = serde_json::from_slice(&valid_json).unwrap();
    st.subject.push(ResourceDescriptor {
        name: "a.out".to_owned(),
        ..ResourceDescriptor::default()
    });
    let with_subject = serde_json::to_vec(&st).unwrap();
    assert!(verify_embedded_provenance(&with_subject, source).is_err());

    // Wrong buildType rejected
    let mut st: Statement = serde_json::from_slice(&valid_json).unwrap();
    st.predicate.build_definition.build_type = "https://untrusted.example/v1".to_owned();
    let bad_build_type = serde_json::to_vec(&st).unwrap();
    assert!(verify_embedded_provenance(&bad_build_type, source).is_err());

    // Empty builder ID rejected
    let mut st: Statement = serde_json::from_slice(&valid_json).unwrap();
    st.predicate.run_details.builder.id.clear();
    let no_builder = serde_json::to_vec(&st).unwrap();
    assert!(verify_embedded_provenance(&no_builder, source).is_err());
}

#[test]
fn strategy_verification_checks_name_chain_target_and_hash() {
    let source = Hash::bytes(b"src");
    let chain = Hash::bytes(b"chain-basis");
    let target = "x86_64-unknown-linux-gnu";

    for strat_name in [STRATEGY_LLVM_COMPATIBLE, STRATEGY_CRANELIFT_STYLE] {
        let p = StrategyProposal {
            version: 1,
            source,
            basis: chain,
            target: target.to_owned(),
            config: Hash::bytes(b"cfg"),
            name: strat_name.to_owned(),
            rules: vec!["aegraph".to_owned()],
            hash: Hash::ZERO,
        }
        .with_computed_hash();
        let cv = strategy_certificate(&p);
        let decoded = check_strategy(&cv, chain, target).expect("valid strategy");
        assert_eq!(decoded, p);

        // Wrong chain basis rejected
        assert!(check_strategy(&cv, Hash::bytes(b"wrong-chain"), target).is_err());
        // Wrong target rejected
        assert!(check_strategy(&cv, chain, "wasm32-wasi").is_err());
    }

    // Unknown strategy name rejected
    let bad_name = StrategyProposal {
        version: 1,
        source,
        basis: chain,
        target: target.to_owned(),
        config: Hash::ZERO,
        name: "arbitrary-untrusted".to_owned(),
        rules: vec!["r1".to_owned()],
        hash: Hash::ZERO,
    }
    .with_computed_hash();
    assert!(check_strategy(&strategy_certificate(&bad_name), chain, target).is_err());
}

// ============================================================================
// 6. Full End-to-End Parallel Strict Verifier Tests
// ============================================================================

#[test]
fn verify_artifact_accepts_full_strict_elf_and_rejects_tampered_certificate() {
    let source = Hash::bytes(b"fn id(x: Int) -> Int = x");
    let (m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        vec![],
        vec![],
        Some(make_valid_provenance_json(source)),
        Some("proved".to_owned()),
    );
    let raw = encode_manifest(&m);
    let bid = Hash::bytes(&raw);
    let elf = build_elf64_object(Some(&raw), Some(bid.as_bytes()), true, &["main", "id_opt"]);

    let opts = VerifyOptions {
        source: Some(source),
        strict: true,
        require_provenance: true,
        require_machine_proof: true,
    };
    let checkers = CheckerMap::default();
    let rep = verify_artifact(&elf, &opts, &checkers).expect("verify_artifact returned Ok");
    assert!(rep.valid, "valid ELF failed verification: {:?}", rep.failures);
    assert_eq!(rep.source, source);
    assert_eq!(rep.target, "x86_64-unknown-linux-gnu");
    assert!(rep.checks.contains(&"core-kernel".to_owned()));
    assert!(rep.checks.contains(&"build-id".to_owned()));
    assert!(rep.checks.contains(&"provenance".to_owned()));
    assert!(rep.checks.contains(&"no-gc-rc".to_owned()));
    assert!(rep.checks.contains(&"artifact-code-binding".to_owned()));

    // Tamper with a certificate inside the manifest (while keeping CBOR valid)
    // and keep the old build-id to confirm BOTH build-id and certificate checks fail.
    let mut tampered_validation = unpack_validation(&m.validation).unwrap();
    tampered_validation.entries[0].certificate.proof[0] ^= 0x01;
    let mut tampered_m = m.clone();
    tampered_m.validation = pack_validation(&tampered_validation).unwrap();
    let tampered_raw = encode_manifest(&tampered_m);
    let tampered_elf = build_elf64_object(
        Some(&tampered_raw),
        Some(bid.as_bytes()), // stale build-id!
        true,
        &["main"],
    );
    let rep = verify_artifact(&tampered_elf, &opts, &checkers).expect("report produced");
    assert!(!rep.valid, "tampered ELF must fail verification");
    assert!(
        rep.failures.iter().any(|f| f.starts_with("build-id:")),
        "expected build-id failure in {:?}",
        rep.failures
    );
    assert!(
        rep.failures
            .iter()
            .any(|f| f.starts_with("pass 0 ") || f.starts_with("certificate-chain:")),
        "expected certificate failure in {:?}",
        rep.failures
    );
}

#[test]
fn verify_artifact_wasm_code_binding_accepts_valid_and_rejects_tampered_code() {
    let source = Hash::bytes(b"wasm-source");
    let pre_manifest_wasm = build_clean_wasm(None);
    let wasm_hash = Hash::bytes(&pre_manifest_wasm);

    let wasm_refl = ReflCert {
        version: 1,
        function: Hash::bytes(b"id_opt"),
        pass: "encode".to_owned(),
        before_ir: Hash::bytes(b"mir-final"),
        after_ir: wasm_hash,
        precondition: Hash::ZERO,
        claims: vec![Claim {
            relation: "wasm-validated".to_owned(),
            before: Hash::bytes(b"mir-final"),
            after: wasm_hash,
            solver: Hash::ZERO,
            proof: wasm_hash,
        }],
        solver_certificates: vec![],
    };

    let (m, _) = build_complete_manifest_and_validation(
        source,
        "wasm32-wasi",
        vec![("encode".to_owned(), wasm_refl)],
        vec![pre_manifest_wasm.clone()],
        Some(make_valid_provenance_json(source)),
        Some("proved".to_owned()),
    );
    let raw = encode_manifest(&m);
    let wasm_artifact = build_clean_wasm(Some(&raw));

    let mut checkers = CheckerMap::default();
    checkers.insert(
        "wasm-validated".to_owned(),
        claim_checker(|_before, after, payload| {
            if Hash::bytes(payload) == after {
                Ok(())
            } else {
                Err(CertError::External("wasm hash mismatch".into()))
            }
        }),
    );

    let opts = VerifyOptions {
        source: Some(source),
        strict: true,
        require_provenance: true,
        require_machine_proof: true,
    };
    let rep = verify_artifact(&wasm_artifact, &opts, &checkers).expect("verify wasm");
    assert!(rep.valid, "valid Wasm artifact failed: {:?}", rep.failures);

    // Tamper with a valid Wasm instruction byte (change `local.get 0` -> `nop` or append custom section)
    let mut tampered_module = WasmModule::new();
    let mut types = TypeSection::new();
    types.ty().function(
        [
            EncValType::I32,
            EncValType::I64,
            EncValType::F32,
            EncValType::F64,
            EncValType::V128,
        ],
        [EncValType::I32],
    );
    tampered_module.section(&types);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    tampered_module.section(&funcs);
    let mut codes = CodeSection::new();
    let mut f = Function::new([]);
    f.instruction(&Instruction::I32Const(99)); // tampered executable code!
    f.instruction(&Instruction::End);
    codes.function(&f);
    tampered_module.section(&codes);
    tampered_module.section(&CustomSection {
        name: std::borrow::Cow::Borrowed(WASM_MANIFEST_SECTION),
        data: std::borrow::Cow::Borrowed(&raw),
    });
    let tampered_wasm = tampered_module.finish();

    let rep = verify_artifact(&tampered_wasm, &opts, &checkers).expect("tampered wasm report");
    assert!(!rep.valid, "tampered Wasm code must fail verification");
    assert!(
        rep.failures
            .iter()
            .any(|f| f.starts_with("artifact-code-binding:")),
        "expected artifact-code-binding failure, got: {:?}",
        rep.failures
    );
}

#[test]
fn strict_mode_rejects_unverified_refused_and_decoded_only_claims() {
    let source = Hash::bytes(b"strict-policy-source");

    // 1. Unverified backend pass: allowed in non-strict, rejected in strict mode.
    {
        let (mut m, mut v) = build_complete_manifest_and_validation(
            source,
            "x86_64-unknown-linux-gnu",
            vec![],
            vec![],
            None,
            Some("proved".to_owned()),
        );
        v.entries.push(Entry::unverified(
            "superopt-block",
            "no verifier for peephole",
            Hash::bytes(b"b0"),
            Hash::bytes(b"b1"),
        ));
        let chain = chain_digest(&v.entries).unwrap();
        let pipe = pipeline_certificate(source, v.start, m.final_hash, chain, &v.entries);
        m.certificate_chain = chain;
        m.translation_validation = pipe.hash();
        m.pass_unverified = 1;
        m.validation = pack_validation(&v).unwrap();

        let raw = encode_manifest(&m);
        let elf = build_elf64_object(Some(&raw), Some(Hash::bytes(&raw).as_bytes()), true, &["main"]);
        let checkers = CheckerMap::default();

        let non_strict = verify_artifact(&elf, &VerifyOptions::default(), &checkers).unwrap();
        assert!(non_strict.valid, "non-strict should pass: {:?}", non_strict.failures);

        let strict = verify_artifact(
            &elf,
            &VerifyOptions {
                strict: true,
                ..VerifyOptions::default()
            },
            &checkers,
        )
        .unwrap();
        assert!(!strict.valid, "strict must reject unverified pass");
        assert!(strict.failures.iter().any(|f| f.contains("unverified")));
    }

    // 2. ChangesRefused > 0 in backend_report: rejected in strict mode.
    {
        let (mut m, _) = build_complete_manifest_and_validation(
            source,
            "x86_64-unknown-linux-gnu",
            vec![],
            vec![],
            None,
            Some("proved".to_owned()),
        );
        let mut br = BTreeMap::new();
        br.insert("ChangesRefused".to_owned(), CborValue::Uint(2));
        m.backend_report = Some(br);
        let raw = encode_manifest(&m);
        let elf = build_elf64_object(Some(&raw), Some(Hash::bytes(&raw).as_bytes()), true, &["main"]);
        let checkers = CheckerMap::default();

        let strict = verify_artifact(
            &elf,
            &VerifyOptions {
                strict: true,
                ..VerifyOptions::default()
            },
            &checkers,
        )
        .unwrap();
        assert!(!strict.valid);
        assert!(
            strict
                .failures
                .iter()
                .any(|f| f.starts_with("strict-no-refused-changes:"))
        );
    }

    // 3. L1 "decoded" fallback claim + non-"proved" machine_validation rejected under require_machine_proof.
    {
        let decoded_payload = format!("x86_64\0{}\0", hex::encode(SAMPLE_ELF_TEXT)).into_bytes();
        let decoded_hash = Hash::bytes(&decoded_payload);
        let text_hash = Hash::bytes(SAMPLE_ELF_TEXT);
        let decoded_refl = ReflCert {
            version: 1,
            function: Hash::bytes(b"id_opt"),
            pass: "copy-elide".to_owned(),
            before_ir: Hash::bytes(b"mir-a"),
            after_ir: text_hash,
            precondition: Hash::ZERO,
            claims: vec![Claim {
                relation: "decoded".to_owned(),
                before: Hash::bytes(b"mir-a"),
                after: text_hash,
                solver: Hash::ZERO,
                proof: decoded_hash,
            }],
            solver_certificates: vec![],
        };
        let (m, _) = build_complete_manifest_and_validation(
            source,
            "x86_64-unknown-linux-gnu",
            vec![("copy-elide".to_owned(), decoded_refl)],
            vec![decoded_payload],
            None,
            Some("decoded-fallback".to_owned()),
        );
        let raw = encode_manifest(&m);
        let elf = build_elf64_object(Some(&raw), Some(Hash::bytes(&raw).as_bytes()), true, &["main"]);

        let mut checkers = CheckerMap::default();
        checkers.insert("decoded".to_owned(), claim_checker(|_, _, _| Ok(())));

        let non_strict = verify_artifact(&elf, &VerifyOptions::default(), &checkers).unwrap();
        assert!(non_strict.valid, "non-strict accepts decoded: {:?}", non_strict.failures);

        let strict_mp = verify_artifact(
            &elf,
            &VerifyOptions {
                strict: true,
                require_machine_proof: true,
                ..VerifyOptions::default()
            },
            &checkers,
        )
        .unwrap();
        assert!(!strict_mp.valid);
        assert!(
            strict_mp
                .failures
                .iter()
                .any(|f| f.starts_with("strict-machine-validation:"))
        );
        assert!(
            strict_mp
                .failures
                .iter()
                .any(|f| f.starts_with("strict-machine-proof:"))
        );
    }
}

#[test]
fn parallel_verify_artifact_is_strictly_deterministic_under_rayon() {
    let source = Hash::bytes(b"parallel-determinism-source");
    let mut extra_backend = Vec::new();
    let mut extra_payloads = Vec::new();

    // Create 20 backend passes: mix of valid and deliberately failing fold claims
    // so Rayon executes them concurrently and must report identical ordered results.
    for i in 0u64..20 {
        let valid = i % 5 != 2;
        let payload = if valid {
            format!("add {} {} {}", i, i + 1, 2 * i + 1).into_bytes()
        } else {
            format!("add {} {} {}", i, i + 1, 999999).into_bytes()
        };
        let p_hash = Hash::bytes(&payload);
        extra_payloads.push(payload);

        let before = Hash::bytes(&format!("mir-before-{i}").into_bytes());
        let after = Hash::bytes(&format!("mir-after-{i}").into_bytes());
        let pass_name = format!("backend-pass-{i:02}");
        let refl = ReflCert {
            version: 1,
            function: Hash::bytes(b"id_opt"),
            pass: pass_name.clone(),
            before_ir: before,
            after_ir: after,
            precondition: Hash::ZERO,
            claims: vec![Claim {
                relation: "fold".to_owned(),
                before,
                after,
                solver: Hash::ZERO,
                proof: p_hash,
            }],
            solver_certificates: vec![],
        };
        extra_backend.push((pass_name, refl));
    }

    let (m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        extra_backend,
        extra_payloads,
        Some(make_valid_provenance_json(source)),
        Some("proved".to_owned()),
    );
    let raw = encode_manifest(&m);
    let elf = build_elf64_object(Some(&raw), Some(Hash::bytes(&raw).as_bytes()), true, &["main"]);

    let opts = VerifyOptions {
        source: Some(source),
        strict: true,
        require_provenance: true,
        require_machine_proof: true,
    };
    let checkers = CheckerMap::default();

    let baseline = verify_artifact(&elf, &opts, &checkers).expect("baseline report");
    assert!(!baseline.valid);
    assert_eq!(
        baseline.failures.len(),
        4,
        "expected exactly 4 deterministic failing backend passes, got: {:?}",
        baseline.failures
    );

    for run in 0..8 {
        let current = verify_artifact(&elf, &opts, &checkers).expect("repeated run");
        assert_eq!(
            current, baseline,
            "parallel verification output drifted on run {run}"
        );
    }
}

#[test]
fn verify_artifact_rejects_missing_text_missing_provenance_and_wrong_source() {
    let source = Hash::bytes(b"src-binding-test");
    let (m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        vec![],
        vec![],
        None, // no provenance
        Some("proved".to_owned()),
    );
    let raw = encode_manifest(&m);
    let elf_no_text = build_elf64_object(Some(&raw), Some(Hash::bytes(&raw).as_bytes()), false, &[]);

    let opts = VerifyOptions {
        source: Some(Hash::bytes(b"other-source")),
        strict: true,
        require_provenance: true,
        require_machine_proof: true,
    };
    let rep = verify_artifact(&elf_no_text, &opts, &CheckerMap::default()).expect("report");
    assert!(!rep.valid);
    assert!(rep.failures.iter().any(|f| f.starts_with("source-hash:")));
    assert!(
        rep.failures
            .iter()
            .any(|f| f.starts_with("provenance-required:"))
    );
    assert!(
        rep.failures
            .iter()
            .any(|f| f.starts_with("artifact-code-binding:"))
    );
}

#[test]
fn verify_artifact_replays_proof_erased_relation_and_accepts_inline_validation_map() {
    let source = Hash::bytes(b"proof-erasure-src");
    let core_bytes = sample_admitted_core_bytes(source, "id");
    let core_hash = Hash::bytes(&core_bytes);

    // Proof erasure on a proof-free module produces an identical ModuleData encoding.
    let e_erase = Entry::certified(
        "check-erasure",
        "transformed",
        "proof-erased",
        core_hash,
        core_hash,
        Hash::bytes(b"erased-0"),
    );
    let entries = vec![e_erase];
    let chain = chain_digest(&entries).unwrap();
    let pipe = pipeline_certificate(source, core_hash, core_hash, chain, &entries);

    let validation = Validation {
        start: core_hash,
        entries,
        backend: vec![],
        payloads: BTreeMap::new(),
        modules: BTreeMap::new(),
        core: core_bytes,
    };
    let packed_bytes = pack_validation(&validation).unwrap();
    let packed_cbor_map = CborValue::decode_canonical(&packed_bytes).unwrap();

    // Build a manifest where `"validation"` is an inline CBOR map (Go wire form)
    // and confirm `decode_manifest` + `verify_artifact` accept it seamlessly.
    let mut m = Manifest {
        version: MANIFEST_VERSION,
        source,
        core: core_hash,
        final_hash: core_hash,
        target: "x86_64-unknown-linux-gnu".to_owned(),
        certificate_chain: chain,
        translation_validation: pipe.hash(),
        validation: packed_bytes,
        machine_validation: Some("none".to_owned()),
        ..Manifest::default()
    };
    let mut map_entries = match m.to_cbor_value() {
        CborValue::Map(entries) => entries,
        _ => unreachable!(),
    };
    for (k, v) in &mut map_entries {
        if *k == CborValue::Text(KEY_VALIDATION.to_owned()) {
            *v = packed_cbor_map.clone();
        }
    }
    let inline_raw = CborValue::Map(map_entries).encode_canonical();
    m.validation = pack_validation(&validation).unwrap();
    let decoded = decode_manifest(&inline_raw).expect("decode inline PackedValidation map");
    assert_eq!(unpack_validation(&decoded.validation).unwrap(), validation);

    let elf = build_elf64_object(
        Some(&inline_raw),
        Some(Hash::bytes(&inline_raw).as_bytes()),
        true,
        &["main"],
    );
    let rep = verify_artifact(
        &elf,
        &VerifyOptions {
            source: Some(source),
            strict: false,
            require_provenance: false,
            require_machine_proof: false,
        },
        &CheckerMap::default(),
    )
    .expect("verify proof-erased ELF");
    assert!(rep.valid, "proof-erased ELF failed: {:?}", rep.failures);

    // Under `require_machine_proof: true`, `machine_validation: Some("none")` and
    // zero STAGE_ENCODE claims MUST be rejected!
    let strict_rep = verify_artifact(
        &elf,
        &VerifyOptions {
            source: Some(source),
            strict: true,
            require_provenance: false,
            require_machine_proof: true,
        },
        &CheckerMap::default(),
    )
    .expect("strict proof-erased ELF report");
    assert!(!strict_rep.valid, "machine_validation=none must fail require_machine_proof");
    assert!(
        strict_rep
            .failures
            .iter()
            .any(|f| f.starts_with("strict-machine-validation:"))
    );
    assert!(
        strict_rep
            .failures
            .iter()
            .any(|f| f.starts_with("strict-machine-proof:"))
    );
}

// ============================================================================
// 7. Wave 0 Adversarial Tamper-Resistance & Certificate-Binding Tests
// ============================================================================

#[test]
fn tamper_elf_text_byte_flip_rejected_under_strict() {
    let source = Hash::bytes(b"elf-text-tamper-src");
    let (m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        vec![],
        vec![],
        Some(make_valid_provenance_json(source)),
        Some("proved".to_owned()),
    );
    let raw = encode_manifest(&m);
    let bid = Hash::bytes(&raw);
    let opts = VerifyOptions {
        source: Some(source),
        strict: true,
        require_provenance: true,
        require_machine_proof: true,
    };
    let checkers = CheckerMap::default();

    // Clean linked ELF64 ET_DYN passes strict verification.
    let clean_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        SAMPLE_ELF_TEXT,
        &[("_start", 0, SAMPLE_ELF_TEXT.len() as u64)],
        &raw,
        Some(bid.as_bytes()),
        None,
    );
    let rep = verify_artifact(&clean_elf, &opts, &checkers).expect("clean linked elf");
    assert!(rep.valid, "clean linked ELF failed: {:?}", rep.failures);

    // Overwrite a SINGLE instruction byte in `.text` (`mov eax, 42` -> `mov eax, 43`).
    let mut tampered_text = SAMPLE_ELF_TEXT.to_vec();
    tampered_text[1] ^= 0x01;
    let tampered_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        &tampered_text,
        &[("_start", 0, tampered_text.len() as u64)],
        &raw,
        Some(bid.as_bytes()),
        None,
    );
    let tampered_rep = verify_artifact(&tampered_elf, &opts, &checkers).expect("tampered elf");
    assert!(
        !tampered_rep.valid,
        "single-byte .text flip MUST be caught and rejected under strict!"
    );
    assert!(
        tampered_rep
            .failures
            .iter()
            .any(|f| f.starts_with("artifact-code-binding:")),
        "expected artifact-code-binding failure, got: {:?}",
        tampered_rep.failures
    );
}

#[test]
fn tamper_elf_wrong_e_machine_and_cet_property_mismatch_rejected() {
    let source = Hash::bytes(b"elf-arch-cet-src");
    let (mut m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        vec![],
        vec![],
        None,
        Some("proved".to_owned()),
    );
    m.target_cpu = "x86-64-v3,+ibt,+shstk".to_owned();
    let raw = encode_manifest(&m);
    let bid = Hash::bytes(&raw);
    let opts = VerifyOptions {
        source: Some(source),
        strict: true,
        require_provenance: false,
        require_machine_proof: true,
    };
    let checkers = CheckerMap::default();

    // 1. Wrong e_machine (EM_AARCH64 binary with x86_64 manifest) rejected.
    let wrong_arch_elf = build_linked_elf64_exe(
        object::elf::EM_AARCH64,
        SAMPLE_ELF_TEXT,
        &[("_start", 0, SAMPLE_ELF_TEXT.len() as u64)],
        &raw,
        Some(bid.as_bytes()),
        Some(0x3),
    );
    let rep = verify_artifact(&wrong_arch_elf, &opts, &checkers).expect("wrong arch report");
    assert!(!rep.valid, "wrong e_machine must fail verification");
    assert!(
        rep.failures
            .iter()
            .any(|f| f.starts_with("artifact-code-binding:") && f.contains("e_machine")),
        "expected e_machine failure, got: {:?}",
        rep.failures
    );

    // 2. Missing `.note.gnu.property` when `+ibt,+shstk` requested -> rejected.
    let missing_cet_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        SAMPLE_ELF_TEXT,
        &[("_start", 0, SAMPLE_ELF_TEXT.len() as u64)],
        &raw,
        Some(bid.as_bytes()),
        None,
    );
    let rep = verify_artifact(&missing_cet_elf, &opts, &checkers).expect("missing cet report");
    assert!(!rep.valid, "missing .note.gnu.property must fail");
    assert!(
        rep.failures
            .iter()
            .any(|f| f.starts_with("artifact-code-binding:") && f.contains(".note.gnu.property")),
        "got: {:?}",
        rep.failures
    );

    // 3. `.note.gnu.property` with only IBT (missing SHSTK) -> rejected.
    let partial_cet_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        SAMPLE_ELF_TEXT,
        &[("_start", 0, SAMPLE_ELF_TEXT.len() as u64)],
        &raw,
        Some(bid.as_bytes()),
        Some(0x1),
    );
    let rep = verify_artifact(&partial_cet_elf, &opts, &checkers).expect("partial cet report");
    assert!(!rep.valid, "missing SHSTK flag must fail");
    assert!(
        rep.failures
            .iter()
            .any(|f| f.starts_with("artifact-code-binding:") && f.contains("SHSTK")),
        "got: {:?}",
        rep.failures
    );

    // 4. `.note.gnu.property` with both IBT | SHSTK -> accepted!
    let valid_cet_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        SAMPLE_ELF_TEXT,
        &[("_start", 0, SAMPLE_ELF_TEXT.len() as u64)],
        &raw,
        Some(bid.as_bytes()),
        Some(0x3),
    );
    let rep = verify_artifact(&valid_cet_elf, &opts, &checkers).expect("valid cet report");
    assert!(rep.valid, "valid CET ELF failed: {:?}", rep.failures);
}

#[test]
fn tamper_elf_relocation_masked_binding_accepts_linked_call_and_rejects_tamper() {
    let source = Hash::bytes(b"reloc-mask-src");
    // Pre-link `_start`: `call rel32(0); ret` (6 bytes).
    // Linked `_start` at vaddr 0x1000 calls `helper` at vaddr 0x1010 -> disp32 = 0x1010 - 0x1005 = 0x0b.
    let prelink_main: &[u8] = &[0xe8, 0x00, 0x00, 0x00, 0x00, 0xc3];
    let linked_main: &[u8] = &[0xe8, 0x0b, 0x00, 0x00, 0x00, 0xc3];
    let helper_code: &[u8] = &[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3];
    let mut text = Vec::new();
    text.extend_from_slice(linked_main);
    text.resize(0x10, 0x90);
    text.extend_from_slice(helper_code);

    let mvg = sample_valid_mvg_proof();
    let mvg_hash = Hash::bytes(&mvg);
    let main_hash = Hash::bytes(prelink_main);
    let helper_hash = Hash::bytes(helper_code);

    let encode_refl = ReflCert {
        version: 1,
        function: Hash::ZERO,
        pass: "copy-elide".to_owned(),
        before_ir: Hash::bytes(b"mir-after"),
        after_ir: Hash::bytes(b"encoded-both"),
        precondition: Hash::ZERO,
        claims: vec![
            Claim {
                relation: "machine-value-graph".to_owned(),
                before: Hash::bytes(b"mir-after"),
                after: main_hash,
                solver: Hash::ZERO,
                proof: mvg_hash,
            },
            Claim {
                relation: "machine-value-graph".to_owned(),
                before: Hash::bytes(b"mir-after"),
                after: helper_hash,
                solver: Hash::ZERO,
                proof: mvg_hash,
            },
        ],
        solver_certificates: vec![],
    };

    let (m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        vec![("copy-elide".to_owned(), encode_refl)],
        vec![mvg],
        None,
        Some("proved".to_owned()),
    );
    let raw = encode_manifest(&m);
    let bid = Hash::bytes(&raw);
    let opts = VerifyOptions {
        source: Some(source),
        strict: true,
        require_provenance: false,
        require_machine_proof: true,
    };
    let checkers = CheckerMap::default();

    let elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        &text,
        &[("_start", 0, 6), ("helper", 0x10, 6)],
        &raw,
        Some(bid.as_bytes()),
        None,
    );
    let rep = verify_artifact(&elf, &opts, &checkers).expect("linked reloc elf");
    assert!(rep.valid, "valid linked reloc ELF failed: {:?}", rep.failures);

    // Flip `ret` (0xc3) to `nop` (0x90) in `_start` -> MUST fail!
    let mut bad_text = text.clone();
    bad_text[5] = 0x90;
    let bad_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        &bad_text,
        &[("_start", 0, 6), ("helper", 0x10, 6)],
        &raw,
        Some(bid.as_bytes()),
        None,
    );
    let bad_rep = verify_artifact(&bad_elf, &opts, &checkers).expect("tampered reloc elf");
    assert!(!bad_rep.valid, "opcode tamper inside relocated function must fail");

    // Redirect `call` disp32 to mid-instruction garbage (not a defined symbol) -> MUST fail!
    let mut bad_target_text = text;
    bad_target_text[1] = 0x0d; // 0x1005 + 0x0d = 0x1012 (not a symbol!)
    let bad_target_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        &bad_target_text,
        &[("_start", 0, 6), ("helper", 0x10, 6)],
        &raw,
        Some(bid.as_bytes()),
        None,
    );
    let bad_target_rep =
        verify_artifact(&bad_target_elf, &opts, &checkers).expect("bad target reloc elf");
    assert!(
        !bad_target_rep.valid,
        "relocation targeting non-symbol address must fail"
    );
}

#[test]
fn tamper_stripped_build_id_and_stripped_symtab_rejected_under_strict() {
    let source = Hash::bytes(b"stripped-elf-src");
    let (m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        vec![],
        vec![],
        None,
        Some("proved".to_owned()),
    );
    let raw = encode_manifest(&m);
    let bid = Hash::bytes(&raw);
    let opts = VerifyOptions {
        source: Some(source),
        strict: true,
        require_provenance: false,
        require_machine_proof: true,
    };
    let checkers = CheckerMap::default();

    // 1. Linked ELF64 ET_DYN missing `.note.gnu.build-id` -> rejected under strict.
    let no_bid_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        SAMPLE_ELF_TEXT,
        &[("_start", 0, SAMPLE_ELF_TEXT.len() as u64)],
        &raw,
        None,
        None,
    );
    let rep = verify_artifact(&no_bid_elf, &opts, &checkers).expect("no build-id report");
    assert!(!rep.valid, "missing .note.gnu.build-id must fail under strict");
    assert!(
        rep.failures.iter().any(|f| f.starts_with("build-id:")),
        "expected build-id failure, got: {:?}",
        rep.failures
    );

    // 2. Stripped ELF64 ET_DYN missing `.symtab` -> rejected by both code-binding and strict A13!
    let stripped_elf = build_linked_elf64_exe(
        object::elf::EM_X86_64,
        SAMPLE_ELF_TEXT,
        &[], // no .symtab!
        &raw,
        Some(bid.as_bytes()),
        None,
    );
    assert!(
        matches!(
            verify_no_gc_rc_strict(&stripped_elf, false),
            Err(ManifestError::AxiomA13(_))
        ),
        "verify_no_gc_rc_strict must reject stripped ELF without machine proof binding"
    );
    let rep = verify_artifact(&stripped_elf, &opts, &checkers).expect("stripped elf report");
    assert!(!rep.valid, "stripped ELF must fail under strict");
    assert!(
        rep.failures
            .iter()
            .any(|f| f.starts_with("artifact-code-binding:")),
        "got: {:?}",
        rep.failures
    );
    assert!(
        rep.failures.iter().any(|f| f.starts_with("no-gc-rc:")),
        "got: {:?}",
        rep.failures
    );
}

#[test]
fn tamper_forged_core_entry_unverified_or_broken_chain_rejected() {
    let source = Hash::bytes(b"core-chain-tamper-src");
    let checkers = CheckerMap::default();

    // 1. Forged CORE entry with `status: "unverified"` MUST NOT be misclassified as backend.
    {
        let (mut m, mut v) = build_complete_manifest_and_validation(
            source,
            "x86_64-unknown-linux-gnu",
            vec![],
            vec![],
            None,
            Some("proved".to_owned()),
        );
        // Insert a forged unverified CORE entry right after `inline-core` (index 2).
        v.entries.insert(
            2,
            Entry::unverified(
                "forged-core-pass",
                "bypass attempt",
                m.final_hash,
                m.final_hash,
            ),
        );
        let chain = chain_digest(&v.entries).unwrap();
        let pipe = pipeline_certificate(source, v.start, m.final_hash, chain, &v.entries);
        m.certificate_chain = chain;
        m.translation_validation = pipe.hash();
        m.validation = pack_validation(&v).unwrap();
        let raw = encode_manifest(&m);
        let elf = build_elf64_object(
            Some(&raw),
            Some(Hash::bytes(&raw).as_bytes()),
            true,
            &["main"],
        );

        // MUST fail even in non-strict mode!
        let rep = verify_artifact(&elf, &VerifyOptions::default(), &checkers).expect("report");
        assert!(!rep.valid, "forged unverified CORE pass MUST be rejected");
        assert!(
            rep.failures
                .iter()
                .any(|f| f.contains("forged-core-pass") && f.contains("CORE pass status")),
            "expected CORE pass status failure, got: {:?}",
            rep.failures
        );
    }

    // 2. Forged CORE entry after strategy with broken `before != prev` MUST fail.
    {
        let (mut m, mut v) = build_complete_manifest_and_validation(
            source,
            "x86_64-unknown-linux-gnu",
            vec![],
            vec![],
            None,
            Some("proved".to_owned()),
        );
        // Place a CORE entry after `strategy` (index 3) with a broken `before` hash!
        let broken = Entry::certified(
            "inline-core",
            "transformed",
            "identity",
            Hash::bytes(b"broken-before"),
            m.final_hash,
            Hash::bytes(b"ok"),
        );
        v.entries.insert(3, broken);
        let chain = chain_digest(&v.entries).unwrap();
        let pipe = pipeline_certificate(source, v.start, m.final_hash, chain, &v.entries);
        m.certificate_chain = chain;
        m.translation_validation = pipe.hash();
        m.validation = pack_validation(&v).unwrap();
        let raw = encode_manifest(&m);
        let elf = build_elf64_object(
            Some(&raw),
            Some(Hash::bytes(&raw).as_bytes()),
            true,
            &["main"],
        );

        let rep = verify_artifact(&elf, &VerifyOptions::default(), &checkers).expect("report");
        assert!(!rep.valid, "broken CORE chain after strategy MUST fail");
        assert!(
            rep.failures
                .iter()
                .any(|f| f.contains("does not consume the previous pass's output")),
            "expected chain continuity error, got: {:?}",
            rep.failures
        );
    }

    // 3. Disconnected STAGE_BUILD `reference-lowering` claim (`before != manifest.final_hash`) fails.
    {
        let ref_payload = b"fn id_opt() -> i64 { ret 0 }".to_vec();
        let ref_hash = Hash::bytes(&ref_payload);
        let disconnected_build = ReflCert {
            version: 1,
            function: Hash::ZERO,
            pass: "unbox".to_owned(),
            before_ir: Hash::bytes(b"unrelated-core-module"),
            after_ir: ref_hash,
            precondition: Hash::ZERO,
            claims: vec![Claim {
                relation: "reference-lowering".to_owned(),
                before: Hash::bytes(b"unrelated-core-module"),
                after: ref_hash,
                solver: Hash::ZERO,
                proof: ref_hash,
            }],
            solver_certificates: vec![],
        };
        let (m, _) = build_complete_manifest_and_validation(
            source,
            "x86_64-unknown-linux-gnu",
            vec![("unbox".to_owned(), disconnected_build)],
            vec![ref_payload],
            None,
            Some("proved".to_owned()),
        );
        let raw = encode_manifest(&m);
        let elf = build_elf64_object(
            Some(&raw),
            Some(Hash::bytes(&raw).as_bytes()),
            true,
            &["main"],
        );
        let mut ext = CheckerMap::default();
        ext.insert("reference-lowering".to_owned(), claim_checker(|_, _, _| Ok(())));
        let rep = verify_artifact(&elf, &VerifyOptions::default(), &ext).expect("report");
        assert!(!rep.valid, "disconnected STAGE_BUILD must fail backend-linkage");
        assert!(
            rep.failures.iter().any(|f| f.starts_with("backend-linkage:")),
            "expected backend-linkage failure, got: {:?}",
            rep.failures
        );
    }
}

#[test]
fn tamper_machine_validation_none_or_missing_rejected_under_require_machine_proof() {
    let source = Hash::bytes(b"mv-policy-src");
    let checkers = CheckerMap::default();

    for mv in [None, Some("none".to_owned()), Some("none: skipped".to_owned())] {
        let (m, _) = build_complete_manifest_and_validation(
            source,
            "x86_64-unknown-linux-gnu",
            vec![],
            vec![],
            None,
            mv.clone(),
        );
        let raw = encode_manifest(&m);
        let elf = build_elf64_object(
            Some(&raw),
            Some(Hash::bytes(&raw).as_bytes()),
            true,
            &["main"],
        );

        let rep = verify_artifact(
            &elf,
            &VerifyOptions {
                require_machine_proof: true,
                ..VerifyOptions::default()
            },
            &checkers,
        )
        .expect("report");
        assert!(
            !rep.valid,
            "machine_validation={mv:?} must fail require_machine_proof"
        );
        assert!(
            rep.failures
                .iter()
                .any(|f| f.starts_with("strict-machine-validation:")),
            "expected strict-machine-validation failure for {mv:?}, got: {:?}",
            rep.failures
        );
    }
}

#[test]
fn tamper_wasm_gc_instructions_and_unbound_wasm_rejected() {
    // 1. Wasm module with GC instruction (`ref.null any`) in CodeSection rejected by Axiom A13.
    {
        let mut m = WasmModule::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut codes = CodeSection::new();
        let mut f = Function::new([]);
        f.instruction(&Instruction::RefNull(wasm_encoder::HeapType::Abstract {
            shared: false,
            ty: wasm_encoder::AbstractHeapType::Any,
        }));
        f.instruction(&Instruction::Drop);
        f.instruction(&Instruction::End);
        codes.function(&f);
        m.section(&codes);
        let bytes = m.finish();
        let err = verify_no_gc_rc(&bytes).unwrap_err();
        assert!(matches!(err, ManifestError::AxiomA13(_)), "got: {err}");
    }

    // 2. Wasm module with GC local (`externref`) in CodeSection rejected by Axiom A13.
    {
        let mut m = WasmModule::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut codes = CodeSection::new();
        let mut f = Function::new([(1, EncValType::Ref(EncRefType::EXTERNREF))]);
        f.instruction(&Instruction::End);
        codes.function(&f);
        m.section(&codes);
        let bytes = m.finish();
        let err = verify_no_gc_rc(&bytes).unwrap_err();
        assert!(matches!(err, ManifestError::AxiomA13(_)), "got: {err}");
    }

    // 3. Wasm artifact WITHOUT any `"wasm-validated"` claim MUST fail unconditional code binding!
    {
        let source = Hash::bytes(b"unbound-wasm-src");
        let (m, _) = build_complete_manifest_and_validation(
            source,
            "wasm32-wasi",
            vec![], // NO wasm-validated claim!
            vec![],
            None,
            Some("proved".to_owned()),
        );
        let raw = encode_manifest(&m);
        let wasm_artifact = build_clean_wasm(Some(&raw));
        let rep = verify_artifact(
            &wasm_artifact,
            &VerifyOptions::default(),
            &CheckerMap::default(),
        )
        .expect("report");
        assert!(
            !rep.valid,
            "Wasm artifact missing wasm-validated claim MUST fail unconditional code binding"
        );
        assert!(
            rep.failures
                .iter()
                .any(|f| f.starts_with("artifact-code-binding:")),
            "expected artifact-code-binding failure, got: {:?}",
            rep.failures
        );
    }
}

#[test]
fn manifest_typed_sbom_roundtrip_and_tamper_rejection() {
    let source = Hash::bytes(b"sbom-src");
    let doc = br#"{"bomFormat":"CycloneDX","specVersion":"1.6","components":[]}"#.to_vec();
    let sbom = SbomRef {
        format: "cyclonedx".to_owned(),
        spec_version: "1.6".to_owned(),
        media_type: "application/vnd.cyclonedx+json".to_owned(),
        digest: Hash::bytes(&doc),
        document: Some(doc.clone()),
    };

    let (base_m, _) = build_complete_manifest_and_validation(
        source,
        "x86_64-unknown-linux-gnu",
        vec![],
        vec![],
        None,
        Some("proved".to_owned()),
    );
    // Existing manifests omitting sbom decode with `sbom() == Ok(None)`.
    let decoded_without = decode_manifest(&encode_manifest(&base_m)).expect("decode without sbom");
    assert_eq!(decoded_without.sbom().expect("sbom none"), None);

    // Manifest with typed SbomRef round-trips cleanly in canonical CBOR.
    let m_with_sbom = base_m.with_sbom(sbom.clone());
    let wire = encode_manifest(&m_with_sbom);
    let decoded = decode_manifest(&wire).expect("decode with sbom");
    assert_eq!(decoded.sbom().expect("sbom some"), Some(sbom));
    assert_eq!(encode_manifest(&decoded), wire);

    // Tampered SBOM document digest rejected by `decode_manifest`.
    let mut bad_m = decoded;
    let bad_sbom = SbomRef {
        format: "cyclonedx".to_owned(),
        spec_version: "1.6".to_owned(),
        media_type: "application/vnd.cyclonedx+json".to_owned(),
        digest: Hash::bytes(b"different-doc"),
        document: Some(doc),
    };
    bad_m.set_sbom(Some(bad_sbom));
    let bad_wire = encode_manifest(&bad_m);
    assert!(matches!(
        decode_manifest(&bad_wire),
        Err(ManifestError::Schema(_))
    ));
}
