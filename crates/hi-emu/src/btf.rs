//! Linux BTF (`.BTF`) and `.BTF.ext` parser and validator matching the kernel's
//! `btf_parse`, `check_btf_func`, and `check_btf_line` rules.

use hashbrown::{HashMap, HashSet};

use crate::error::EmuError;

/// BTF header magic (`0xeb9f`).
pub const BTF_MAGIC: u16 = 0xeb9f;

/// All 20 standard BTF type kinds (`include/uapi/linux/btf.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BtfKind {
    Void = 0,
    Int = 1,
    Ptr = 2,
    Array = 3,
    Struct = 4,
    Union = 5,
    Enum = 6,
    Fwd = 7,
    Typedef = 8,
    Volatile = 9,
    Const = 10,
    Restrict = 11,
    Func = 12,
    FuncProto = 13,
    Var = 14,
    Datasec = 15,
    Float = 16,
    DeclTag = 17,
    TypeTag = 18,
    Enum64 = 19,
}

impl TryFrom<u8> for BtfKind {
    type Error = u8;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Void),
            1 => Ok(Self::Int),
            2 => Ok(Self::Ptr),
            3 => Ok(Self::Array),
            4 => Ok(Self::Struct),
            5 => Ok(Self::Union),
            6 => Ok(Self::Enum),
            7 => Ok(Self::Fwd),
            8 => Ok(Self::Typedef),
            9 => Ok(Self::Volatile),
            10 => Ok(Self::Const),
            11 => Ok(Self::Restrict),
            12 => Ok(Self::Func),
            13 => Ok(Self::FuncProto),
            14 => Ok(Self::Var),
            15 => Ok(Self::Datasec),
            16 => Ok(Self::Float),
            17 => Ok(Self::DeclTag),
            18 => Ok(Self::TypeTag),
            19 => Ok(Self::Enum64),
            other => Err(other),
        }
    }
}

/// Struct/union member, function prototype parameter, or `DATASEC` variable entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BtfMember {
    pub name: String,
    pub type_id: u32,
    /// Bit offset for struct/union members (or byte offset for `DATASEC` entries).
    pub offset: u32,
    /// Entry size in bytes (`DATASEC` only).
    pub size: u32,
}

/// One parsed BTF type record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BtfType {
    pub kind: BtfKind,
    pub name: String,
    pub vlen: u16,
    pub kind_flag: bool,
    /// Byte size (`INT`, `STRUCT`, `UNION`, `ENUM`, `ENUM64`, `DATASEC`, `FLOAT`)
    /// or referenced type ID (`PTR`, `TYPEDEF`, qualifiers, `FUNC`, `FUNC_PROTO`,
    /// `VAR`, `DECL_TAG`, `TYPE_TAG`).
    pub size_or_type: u32,
    pub int_encoding: u32,
    pub int_bits: u32,
    pub elem: u32,
    pub index: u32,
    pub nelems: u32,
    pub linkage: u32,
    pub members: Vec<BtfMember>,
}

impl Default for BtfType {
    fn default() -> Self {
        Self {
            kind: BtfKind::Void,
            name: String::new(),
            vlen: 0,
            kind_flag: false,
            size_or_type: 0,
            int_encoding: 0,
            int_bits: 0,
            elem: 0,
            index: 0,
            nelems: 0,
            linkage: 0,
            members: Vec::new(),
        }
    }
}

/// Parsed and validated `.BTF` section (`types[0]` is `Void`).
#[derive(Debug, Clone)]
pub struct Btf {
    pub types: Vec<BtfType>,
    strings: Vec<u8>,
}

/// One `.BTF.ext` `func_info` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BtfFuncInfo {
    /// Byte offset of the function's first instruction inside its section.
    pub insn_off: u32,
    /// BTF type ID (must refer to a `BtfKind::Func`).
    pub type_id: u32,
}

/// One `.BTF.ext` `line_info` record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BtfLineInfo {
    /// Byte offset of the instruction inside its section.
    pub insn_off: u32,
    pub file: String,
    pub line: String,
    pub line_num: u32,
    pub col: u32,
    /// Raw `(file_name_off, line_off, line_col)` words.
    pub raw: [u32; 3],
}

/// Parsed and validated `.BTF.ext` section keyed by ELF section name.
#[derive(Debug, Clone, Default)]
pub struct BtfExt {
    pub func_info: HashMap<String, Vec<BtfFuncInfo>>,
    pub line_info: HashMap<String, Vec<BtfLineInfo>>,
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Reports whether `s` is a valid C identifier (`btf_name_valid_identifier`).
#[must_use]
pub fn is_btf_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    for (i, &c) in bytes.iter().enumerate() {
        let ok = c == b'_'
            || c.is_ascii_lowercase()
            || c.is_ascii_uppercase()
            || (i > 0 && c.is_ascii_digit());
        if !ok {
            return false;
        }
    }
    true
}

/// Reports whether `s` is a valid BTF `DATASEC` section name (`btf_name_valid_section`).
#[must_use]
pub fn is_btf_section_name(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty() && bytes.iter().all(|&b| b > b' ' && b <= b'~')
}

impl Btf {
    /// Parses and validates a `.BTF` section blob.
    pub fn parse(data: &[u8]) -> Result<Self, EmuError> {
        if data.len() < 24 || read_u16_le(data, 0) != BTF_MAGIC {
            return Err(EmuError::btf("bad magic or truncated header"));
        }
        if data[2] != 1 || data[3] != 0 {
            return Err(EmuError::btf(format!(
                "version {} flags {}, want 1 and 0",
                data[2], data[3]
            )));
        }
        let hdr = read_u32_le(data, 4) as usize;
        if hdr < 24 || hdr > data.len() {
            return Err(EmuError::btf(format!("header length {hdr}")));
        }
        let type_off = read_u32_le(data, 8) as usize;
        let type_len = read_u32_le(data, 12) as usize;
        let str_off = read_u32_le(data, 16) as usize;
        let str_len = read_u32_le(data, 20) as usize;
        let body = &data[hdr..];

        let type_end = type_off
            .checked_add(type_len)
            .ok_or_else(|| EmuError::btf("type section overflow"))?;
        let str_end = str_off
            .checked_add(str_len)
            .ok_or_else(|| EmuError::btf("string section overflow"))?;
        if type_end > body.len() || str_end > body.len() {
            return Err(EmuError::btf("type or string section beyond the data"));
        }
        if !type_off.is_multiple_of(4) || (type_end > str_off && str_end > type_off) {
            return Err(EmuError::btf("misaligned or overlapping sections"));
        }
        let strings = body[str_off..str_end].to_vec();
        if strings.is_empty() || strings[0] != 0 || *strings.last().unwrap() != 0 {
            return Err(EmuError::btf("the string table must start and end with NUL"));
        }

        let mut btf = Self {
            types: vec![BtfType::default()],
            strings,
        };

        let types_raw = &body[type_off..type_end];
        let mut at = 0usize;
        while at < types_raw.len() {
            if at + 12 > types_raw.len() {
                return Err(EmuError::btf(format!("truncated type at {at}")));
            }
            let name_off = read_u32_le(types_raw, at);
            let info = read_u32_le(types_raw, at + 4);
            let size_or_type = read_u32_le(types_raw, at + 8);
            at += 12;

            let name = btf.str_at(name_off)?;
            let kind_raw = ((info >> 24) & 0x1f) as u8;
            let kind = BtfKind::try_from(kind_raw).map_err(|k| {
                EmuError::btf(format!("type {} has unknown kind {k}", btf.types.len()))
            })?;
            if kind == BtfKind::Void {
                return Err(EmuError::btf(format!(
                    "type {} has explicit void kind 0",
                    btf.types.len()
                )));
            }
            let vlen = (info & 0xffff) as u16;
            let kind_flag = (info >> 31) != 0;

            let type_id = btf.types.len();
            let mut read_words = |count: usize| -> Result<Vec<u32>, EmuError> {
                let bytes = count
                    .checked_mul(4)
                    .ok_or_else(|| EmuError::btf("type word count overflow"))?;
                let end = at
                    .checked_add(bytes)
                    .ok_or_else(|| EmuError::btf("type offset overflow"))?;
                if end > types_raw.len() {
                    return Err(EmuError::btf(format!(
                        "type {type_id} ({name}) truncated"
                    )));
                }
                let mut out = Vec::with_capacity(count);
                for i in 0..count {
                    out.push(read_u32_le(types_raw, at + 4 * i));
                }
                at = end;
                Ok(out)
            };

            let mut t = BtfType {
                kind,
                name: name.clone(),
                vlen,
                kind_flag,
                size_or_type,
                ..BtfType::default()
            };

            match kind {
                BtfKind::Int => {
                    let w = read_words(1)?;
                    t.int_encoding = (w[0] >> 24) & 0xf;
                    t.int_bits = w[0] & 0xff;
                }
                BtfKind::Array => {
                    let w = read_words(3)?;
                    t.elem = w[0];
                    t.index = w[1];
                    t.nelems = w[2];
                }
                BtfKind::Struct | BtfKind::Union => {
                    let w = read_words(3 * usize::from(vlen))?;
                    for i in 0..usize::from(vlen) {
                        let mname = btf.str_at(w[3 * i])?;
                        t.members.push(BtfMember {
                            name: mname,
                            type_id: w[3 * i + 1],
                            offset: w[3 * i + 2],
                            size: 0,
                        });
                    }
                }
                BtfKind::Enum => {
                    let w = read_words(2 * usize::from(vlen))?;
                    for i in 0..usize::from(vlen) {
                        let ename = btf.str_at(w[2 * i])?;
                        t.members.push(BtfMember {
                            name: ename,
                            type_id: 0,
                            offset: w[2 * i + 1],
                            size: 0,
                        });
                    }
                }
                BtfKind::Enum64 => {
                    let w = read_words(3 * usize::from(vlen))?;
                    for i in 0..usize::from(vlen) {
                        let ename = btf.str_at(w[3 * i])?;
                        t.members.push(BtfMember {
                            name: ename,
                            type_id: w[3 * i + 2],
                            offset: w[3 * i + 1],
                            size: 0,
                        });
                    }
                }
                BtfKind::FuncProto => {
                    let w = read_words(2 * usize::from(vlen))?;
                    for i in 0..usize::from(vlen) {
                        let pname = btf.str_at(w[2 * i])?;
                        t.members.push(BtfMember {
                            name: pname,
                            type_id: w[2 * i + 1],
                            offset: 0,
                            size: 0,
                        });
                    }
                }
                BtfKind::Var => {
                    let w = read_words(1)?;
                    t.linkage = w[0];
                }
                BtfKind::Datasec => {
                    let w = read_words(3 * usize::from(vlen))?;
                    for i in 0..usize::from(vlen) {
                        t.members.push(BtfMember {
                            name: String::new(),
                            type_id: w[3 * i],
                            offset: w[3 * i + 1],
                            size: w[3 * i + 2],
                        });
                    }
                }
                BtfKind::DeclTag => {
                    let _ = read_words(1)?;
                }
                BtfKind::Func => {
                    t.linkage = u32::from(vlen);
                }
                BtfKind::Ptr
                | BtfKind::Fwd
                | BtfKind::Typedef
                | BtfKind::Volatile
                | BtfKind::Const
                | BtfKind::Restrict
                | BtfKind::Float
                | BtfKind::TypeTag => {}
                BtfKind::Void => unreachable!(),
            }

            btf.types.push(t);
        }

        btf.check()?;
        Ok(btf)
    }

    /// Reads a NUL-terminated UTF-8/ASCII string from the BTF string table.
    pub fn str_at(&self, off: u32) -> Result<String, EmuError> {
        let start = off as usize;
        if start >= self.strings.len() {
            return Err(EmuError::btf(format!(
                "string offset {off} beyond the {}-byte string table",
                self.strings.len()
            )));
        }
        let end = self.strings[start..]
            .iter()
            .position(|&b| b == 0)
            .map(|rel| start + rel)
            .ok_or_else(|| EmuError::btf(format!("string at {off} is not NUL-terminated")))?;
        String::from_utf8(self.strings[start..end].to_vec())
            .map_err(|e| EmuError::btf(format!("invalid UTF-8 in string table at {off}: {e}")))
    }

    /// Validates all per-kind rules, references, sizes, and acyclicity.
    fn check(&self) -> Result<(), EmuError> {
        let n = self.types.len() as u32;
        let check_ref = |id: u32, t: &BtfType, what: &str| -> Result<(), EmuError> {
            if id >= n {
                return Err(EmuError::btf(format!(
                    "{what} {:?} refers to type {id} of {n}",
                    t.name
                )));
            }
            Ok(())
        };

        // First validate references and modifier chains for cycles.
        for id in 1..n {
            let t = &self.types[id as usize];
            match t.kind {
                BtfKind::Ptr
                | BtfKind::Typedef
                | BtfKind::Volatile
                | BtfKind::Const
                | BtfKind::Restrict
                | BtfKind::TypeTag
                | BtfKind::DeclTag => {
                    check_ref(t.size_or_type, t, "type")?;
                }
                BtfKind::Array => {
                    check_ref(t.elem, t, "array element")?;
                    check_ref(t.index, t, "array index")?;
                }
                BtfKind::Struct | BtfKind::Union => {
                    for m in &t.members {
                        check_ref(m.type_id, t, "member")?;
                    }
                }
                BtfKind::Func => check_ref(t.size_or_type, t, "func")?,
                BtfKind::FuncProto => {
                    check_ref(t.size_or_type, t, "result")?;
                    for p in &t.members {
                        check_ref(p.type_id, t, "parameter")?;
                    }
                }
                BtfKind::Var => check_ref(t.size_or_type, t, "var")?,
                BtfKind::Datasec => {
                    for v in &t.members {
                        check_ref(v.type_id, t, "datasec entry")?;
                    }
                }
                _ => {}
            }
        }

        // Check for cycles in non-pointer reference chains (modifiers, typedefs, vars, arrays, structs).
        for id in 1..n {
            self.check_no_cycle(id)?;
        }

        // Now apply per-kind semantic checks.
        for id in 1..n {
            let t = &self.types[id as usize];
            match t.kind {
                BtfKind::Int => {
                    if t.name.is_empty()
                        || t.size_or_type == 0
                        || t.int_bits > 128
                        || t.int_bits > 8 * t.size_or_type
                        || t.size_or_type > 16
                        || !t.size_or_type.is_power_of_two()
                    {
                        return Err(EmuError::btf(format!(
                            "int {id} ({:?}, {} bytes, {} bits) is malformed",
                            t.name, t.size_or_type, t.int_bits
                        )));
                    }
                }
                BtfKind::Ptr
                | BtfKind::Typedef
                | BtfKind::Volatile
                | BtfKind::Const
                | BtfKind::Restrict
                | BtfKind::TypeTag => {
                    if t.kind == BtfKind::Ptr && !t.name.is_empty() {
                        return Err(EmuError::btf(format!("pointer {id} has a name")));
                    }
                    if t.kind == BtfKind::Typedef && !is_btf_ident(&t.name) {
                        return Err(EmuError::btf(format!(
                            "typedef {id} has the invalid name {:?}",
                            t.name
                        )));
                    }
                }
                BtfKind::Array => {
                    if !t.name.is_empty() {
                        return Err(EmuError::btf(format!("array {id} has a name")));
                    }
                    if self.types[t.index as usize].kind != BtfKind::Int {
                        return Err(EmuError::btf(format!(
                            "array {id} is indexed by a non-int"
                        )));
                    }
                }
                BtfKind::Struct | BtfKind::Union => {
                    if !t.name.is_empty() && !is_btf_ident(&t.name) {
                        return Err(EmuError::btf(format!(
                            "struct {id} has the invalid name {:?}",
                            t.name
                        )));
                    }
                    for m in &t.members {
                        if !m.name.is_empty() && !is_btf_ident(&m.name) {
                            return Err(EmuError::btf(format!(
                                "struct {id} member {:?} has an invalid name",
                                m.name
                            )));
                        }
                        let msize = self.size(m.type_id)?;
                        let (bit_off, bit_sz) = if t.kind_flag {
                            let bf_sz = u64::from(m.offset >> 24);
                            let bo = u64::from(m.offset & 0x00ff_ffff);
                            let sz = if bf_sz > 0 { bf_sz } else { 8 * u64::from(msize) };
                            (bo, sz)
                        } else {
                            (u64::from(m.offset), 8 * u64::from(msize))
                        };
                        if bit_off + bit_sz > 8 * u64::from(t.size_or_type) {
                            return Err(EmuError::btf(format!(
                                "struct {id} member {:?} lies outside its {} bytes",
                                m.name, t.size_or_type
                            )));
                        }
                    }
                }
                BtfKind::Enum | BtfKind::Enum64 => {
                    if !t.name.is_empty() && !is_btf_ident(&t.name) {
                        return Err(EmuError::btf(format!(
                            "enum {id} has the invalid name {:?}",
                            t.name
                        )));
                    }
                    for m in &t.members {
                        if !is_btf_ident(&m.name) {
                            return Err(EmuError::btf(format!(
                                "enum {id} enumerator {:?} has an invalid name",
                                m.name
                            )));
                        }
                    }
                }
                BtfKind::Fwd => {
                    if !is_btf_ident(&t.name) {
                        return Err(EmuError::btf(format!(
                            "fwd {id} has the invalid name {:?}",
                            t.name
                        )));
                    }
                }
                BtfKind::Func => {
                    if !is_btf_ident(&t.name) {
                        return Err(EmuError::btf(format!(
                            "func {id} has the invalid name {:?}",
                            t.name
                        )));
                    }
                    if t.linkage > 2 {
                        return Err(EmuError::btf(format!(
                            "func {:?} has linkage {}",
                            t.name, t.linkage
                        )));
                    }
                    if self.types[t.size_or_type as usize].kind != BtfKind::FuncProto {
                        return Err(EmuError::btf(format!(
                            "func {:?}'s type {} is no prototype",
                            t.name, t.size_or_type
                        )));
                    }
                }
                BtfKind::FuncProto => {
                    if !t.name.is_empty() {
                        return Err(EmuError::btf(format!("prototype {id} has a name")));
                    }
                    for p in &t.members {
                        if !p.name.is_empty() && !is_btf_ident(&p.name) {
                            return Err(EmuError::btf(format!(
                                "prototype {id} parameter {:?} has an invalid name",
                                p.name
                            )));
                        }
                    }
                }
                BtfKind::Var => {
                    if !is_btf_ident(&t.name) || t.linkage > 2 {
                        return Err(EmuError::btf(format!(
                            "var {id} ({:?}, linkage {}) is malformed",
                            t.name, t.linkage
                        )));
                    }
                }
                BtfKind::Datasec => {
                    if !is_btf_section_name(&t.name) {
                        return Err(EmuError::btf(format!(
                            "datasec {id} has the invalid name {:?}",
                            t.name
                        )));
                    }
                    let mut end = 0u32;
                    for v in &t.members {
                        let vt = &self.types[v.type_id as usize];
                        if vt.kind != BtfKind::Var {
                            return Err(EmuError::btf(format!(
                                "datasec {:?} entry {} is no var",
                                t.name, v.type_id
                            )));
                        }
                        if v.offset < end
                            || u64::from(v.offset) + u64::from(v.size) > u64::from(t.size_or_type)
                        {
                            return Err(EmuError::btf(format!(
                                "datasec {:?} entries overlap or overflow",
                                t.name
                            )));
                        }
                        let sz = self.size(vt.size_or_type)?;
                        if sz != v.size {
                            return Err(EmuError::btf(format!(
                                "datasec {:?} entry {:?} is {} bytes, its type {}",
                                t.name, vt.name, v.size, sz
                            )));
                        }
                        end = v.offset + v.size;
                    }
                }
                BtfKind::Float => {
                    if !matches!(t.size_or_type, 2 | 4 | 8 | 12 | 16) {
                        return Err(EmuError::btf(format!(
                            "float {id} has invalid size {}",
                            t.size_or_type
                        )));
                    }
                }
                BtfKind::DeclTag | BtfKind::Void => {}
            }
        }
        Ok(())
    }

    fn check_no_cycle(&self, start: u32) -> Result<(), EmuError> {
        let mut seen = HashSet::new();
        let mut cur = start;
        for _ in 0..32 {
            if !seen.insert(cur) {
                return Err(EmuError::btf(format!("type {start} has a reference cycle")));
            }
            if cur == 0 || (cur as usize) >= self.types.len() {
                return Ok(());
            }
            let t = &self.types[cur as usize];
            match t.kind {
                BtfKind::Typedef
                | BtfKind::Volatile
                | BtfKind::Const
                | BtfKind::Restrict
                | BtfKind::TypeTag
                | BtfKind::Var => {
                    cur = t.size_or_type;
                }
                BtfKind::Array => {
                    cur = t.elem;
                }
                _ => return Ok(()),
            }
        }
        Err(EmuError::btf(format!(
            "type {start}: modifier/array chain too long"
        )))
    }

    /// Computes the byte size of BTF type `id`.
    pub fn size(&self, mut id: u32) -> Result<u32, EmuError> {
        let mut seen = HashSet::new();
        for _ in 0..32 {
            if id == 0 || (id as usize) >= self.types.len() {
                return Err(EmuError::btf(format!("type {id} has no size")));
            }
            if !seen.insert(id) {
                return Err(EmuError::btf(format!("type {id} has a size cycle")));
            }
            let t = &self.types[id as usize];
            match t.kind {
                BtfKind::Int
                | BtfKind::Struct
                | BtfKind::Union
                | BtfKind::Enum
                | BtfKind::Enum64
                | BtfKind::Datasec
                | BtfKind::Float => return Ok(t.size_or_type),
                BtfKind::Ptr => return Ok(8),
                BtfKind::Array => {
                    let elem_sz = self.size(t.elem)?;
                    return elem_sz
                        .checked_mul(t.nelems)
                        .ok_or_else(|| EmuError::btf(format!("array type {id} size overflow")));
                }
                BtfKind::Typedef
                | BtfKind::Volatile
                | BtfKind::Const
                | BtfKind::Restrict
                | BtfKind::TypeTag
                | BtfKind::Var => {
                    id = t.size_or_type;
                }
                _ => {
                    return Err(EmuError::btf(format!(
                        "type {id} (kind {:?}) has no size",
                        t.kind
                    )));
                }
            }
        }
        Err(EmuError::btf(format!(
            "type {id}: modifier chain too long"
        )))
    }

    /// Resolves through typedefs and CVR/type-tag qualifiers.
    #[must_use]
    pub fn resolve(&self, mut id: u32) -> u32 {
        for _ in 0..32 {
            let Some(t) = self.types.get(id as usize) else {
                return id;
            };
            match t.kind {
                BtfKind::Typedef
                | BtfKind::Volatile
                | BtfKind::Const
                | BtfKind::Restrict
                | BtfKind::TypeTag => id = t.size_or_type,
                _ => return id,
            }
        }
        id
    }
}

impl BtfExt {
    /// Parses and validates a `.BTF.ext` section against its associated `.BTF`.
    pub fn parse(data: &[u8], btf: &Btf) -> Result<Self, EmuError> {
        if data.len() < 24 || read_u16_le(data, 0) != BTF_MAGIC || data[2] != 1 || data[3] != 0 {
            return Err(EmuError::btf("btf.ext: bad header"));
        }
        let hdr = read_u32_le(data, 4) as usize;
        if hdr < 24 || hdr > data.len() {
            return Err(EmuError::btf(format!("btf.ext: header length {hdr}")));
        }
        let body = &data[hdr..];
        let mut ext = Self::default();

        type SectionRecFn<'a> = &'a mut dyn FnMut(&str, &[u8]) -> Result<(), EmuError>;
        let parse_section_group =
            |off: usize, len: usize, min_rec: usize, each: SectionRecFn<'_>| -> Result<(), EmuError> {
            if len == 0 {
                return Ok(());
            }
            let end = off
                .checked_add(len)
                .ok_or_else(|| EmuError::btf("btf.ext: section offset overflow"))?;
            if end > body.len() || len < 4 {
                return Err(EmuError::btf("btf.ext: info beyond the section"));
            }
            let info = &body[off..end];
            let rec_sz = read_u32_le(info, 0) as usize;
            if rec_sz < min_rec {
                return Err(EmuError::btf(format!(
                    "btf.ext: record size {rec_sz} below {min_rec}"
                )));
            }
            let mut at = 4usize;
            while at < info.len() {
                if at + 8 > info.len() {
                    return Err(EmuError::btf("btf.ext: truncated section header"));
                }
                let sec_name = btf.str_at(read_u32_le(info, at))?;
                let count = read_u32_le(info, at + 4) as usize;
                at += 8;
                let total = count
                    .checked_mul(rec_sz)
                    .and_then(|b| at.checked_add(b))
                    .ok_or_else(|| EmuError::btf("btf.ext: record count overflow"))?;
                if count == 0 || total > info.len() {
                    return Err(EmuError::btf(format!(
                        "btf.ext: section {sec_name:?} has {count} records beyond the data"
                    )));
                }
                for _ in 0..count {
                    each(&sec_name, &info[at..at + rec_sz])?;
                    at += rec_sz;
                }
            }
            Ok(())
        };

        let func_off = read_u32_le(data, 8) as usize;
        let func_len = read_u32_le(data, 12) as usize;
        parse_section_group(func_off, func_len, 8, &mut |sec, r| {
            let fi = BtfFuncInfo {
                insn_off: read_u32_le(r, 0),
                type_id: read_u32_le(r, 4),
            };
            let Some(ty) = btf.types.get(fi.type_id as usize) else {
                return Err(EmuError::btf(format!(
                    "btf.ext: func_info of {sec} at {} names out-of-range type {}",
                    fi.insn_off, fi.type_id
                )));
            };
            if ty.kind != BtfKind::Func {
                return Err(EmuError::btf(format!(
                    "btf.ext: func_info of {sec} at {} names type {}, no func",
                    fi.insn_off, fi.type_id
                )));
            }
            if !fi.insn_off.is_multiple_of(8) {
                return Err(EmuError::btf(format!(
                    "btf.ext: func_info of {sec} at byte {} is not on an instruction",
                    fi.insn_off
                )));
            }
            let entry = ext.func_info.entry(sec.to_owned()).or_default();
            if let Some(prev) = entry.last()
                && prev.insn_off >= fi.insn_off
            {
                return Err(EmuError::btf(format!(
                    "btf.ext: func_info of {sec} is not in strictly increasing order"
                )));
            }
            entry.push(fi);
            Ok(())
        })?;

        let line_off = read_u32_le(data, 16) as usize;
        let line_len = read_u32_le(data, 20) as usize;
        parse_section_group(line_off, line_len, 16, &mut |sec, r| {
            let file_off = read_u32_le(r, 4);
            let line_str_off = read_u32_le(r, 8);
            let line_col = read_u32_le(r, 12);
            let file = btf.str_at(file_off)?;
            let line = btf.str_at(line_str_off)?;
            let li = BtfLineInfo {
                insn_off: read_u32_le(r, 0),
                file,
                line,
                line_num: line_col >> 10,
                col: line_col & 0x3ff,
                raw: [file_off, line_str_off, line_col],
            };
            if !li.insn_off.is_multiple_of(8) {
                return Err(EmuError::btf(format!(
                    "btf.ext: line_info of {sec} at byte {} is not on an instruction",
                    li.insn_off
                )));
            }
            let entry = ext.line_info.entry(sec.to_owned()).or_default();
            if let Some(prev) = entry.last()
                && prev.insn_off >= li.insn_off
            {
                return Err(EmuError::btf(format!(
                    "btf.ext: line_info of {sec} is not in strictly increasing order"
                )));
            }
            entry.push(li);
            Ok(())
        })?;

        Ok(ext)
    }
}
