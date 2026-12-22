//! Cache-friendly flat open-addressing hash tables and per-round class snapshots
//! reused across normalization rounds with zero per-entry allocations.

use hi_base::VgNodeId;

/// FNV-1a offset basis used for deterministic signature mixing.
pub(crate) const FNV_OFFSET: u64 = 14695981039346656037;
/// Golden-ratio multiplier for Fibonacci hashing.
pub(crate) const FIB_MUL: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
pub(crate) const fn mix_word(h: u64, v: u64) -> u64 {
    let h = (h ^ v).wrapping_mul(FIB_MUL);
    h ^ (h >> 29)
}

/// Slot in [`IdTable`]. `val == 0` marks an empty slot.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct IdSlot {
    pub key: u64,
    pub val: i32,
}

/// Power-of-two linear-probing table from `u64` keys to nonzero `i32` values.
#[derive(Clone, Debug, Default)]
pub(crate) struct IdTable {
    pub slots: Vec<IdSlot>,
    pub used: usize,
    pub shift: u8,
}

impl IdTable {
    pub fn reset(&mut self, hint: usize) {
        let mut size = 16usize;
        while size < hint.saturating_mul(2) {
            size <<= 1;
        }
        if self.slots.len() >= size && self.slots.len() <= 4 * size {
            self.slots.fill(IdSlot::default());
        } else {
            self.slots = vec![IdSlot::default(); size];
        }
        self.used = 0;
        self.shift = (64 - (self.slots.len() - 1).trailing_ones()) as u8;
    }

    #[inline]
    pub fn slot(&self, k: u64) -> usize {
        let mask = self.slots.len() - 1;
        let mut i = (k.wrapping_mul(FIB_MUL) >> self.shift) as usize;
        loop {
            let s = self.slots[i];
            if s.val == 0 || s.key == k {
                return i;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub fn val_at(&self, i: usize) -> i32 {
        self.slots[i].val
    }

    #[inline]
    pub fn get(&self, k: u64) -> i32 {
        self.slots[self.slot(k)].val
    }

    #[inline]
    pub fn put(&mut self, k: u64, v: i32) {
        let i = self.slot(k);
        self.set_slot(i, k, v);
    }

    #[inline]
    pub fn set_slot(&mut self, mut i: usize, k: u64, v: i32) {
        if self.slots[i].val == 0 {
            if 2 * (self.used + 1) > self.slots.len() {
                self.grow();
                i = self.slot(k);
            }
            self.used += 1;
            self.slots[i].key = k;
        }
        self.slots[i].val = v;
    }

    fn grow(&mut self) {
        let new_len = self.slots.len() * 2;
        let old = std::mem::replace(&mut self.slots, vec![IdSlot::default(); new_len]);
        self.shift -= 1;
        for s in old {
            if s.val != 0 {
                let idx = self.slot(s.key);
                self.slots[idx] = s;
            }
        }
    }
}

/// 8-byte slot in [`ChainTable`]. `head == 0` marks an empty slot.
#[derive(Clone, Copy, Debug, Default)]
struct ChainSlot {
    tag: u32,
    head: u32, // 1-based node index; 0 = empty
}

/// Maps 64-bit hashes (indexed by upper 32-bit tag) to 1-based intrusive chain heads.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChainTable {
    slots: Vec<ChainSlot>,
    used: usize,
    shift: u8,
}

impl ChainTable {
    pub fn reset(&mut self, hint: usize) {
        let mut size = 16usize;
        while size < hint.saturating_mul(2) {
            size <<= 1;
        }
        if self.slots.len() >= size && self.slots.len() <= 4 * size {
            self.slots.fill(ChainSlot::default());
        } else {
            self.slots = vec![ChainSlot::default(); size];
        }
        self.used = 0;
        self.shift = (64 - (self.slots.len() - 1).trailing_ones()) as u8;
    }

    #[inline]
    pub fn slot(&self, h: u64) -> usize {
        self.slot_of_tag((h >> 32) as u32)
    }

    #[inline]
    fn slot_of_tag(&self, tag: u32) -> usize {
        let mask = self.slots.len() - 1;
        let mut i = ((tag as u64).wrapping_mul(FIB_MUL) >> self.shift) as usize;
        loop {
            let s = self.slots[i];
            if s.head == 0 || s.tag == tag {
                return i;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub fn head_at(&self, i: usize) -> u32 {
        self.slots[i].head
    }

    #[inline]
    pub fn set_head(&mut self, mut i: usize, h: u64, head: u32) {
        if self.slots[i].head == 0 {
            if 2 * (self.used + 1) > self.slots.len() {
                self.grow();
                i = self.slot(h);
            }
            self.used += 1;
            self.slots[i].tag = (h >> 32) as u32;
        }
        self.slots[i].head = head;
    }

    fn grow(&mut self) {
        let new_len = self.slots.len() * 2;
        let old = std::mem::replace(&mut self.slots, vec![ChainSlot::default(); new_len]);
        self.shift -= 1;
        for s in old {
            if s.head != 0 {
                let idx = self.slot_of_tag(s.tag);
                self.slots[idx] = s;
            }
        }
    }
}

/// Per-class-root snapshot of constant values for one normalization round.
#[derive(Clone, Debug, Default)]
pub(crate) struct Constants {
    pub val: Vec<u64>,
    pub has: Vec<bool>,
}

impl Constants {
    #[inline]
    pub fn reset(&mut self, n: usize) {
        self.val.resize(n, 0);
        self.has.clear();
        self.has.resize(n, false);
    }

    #[inline]
    pub fn at(&self, root: u32) -> Option<u64> {
        let idx = root as usize;
        if idx < self.has.len() && self.has[idx] {
            Some(self.val[idx])
        } else {
            None
        }
    }
}

/// Snapshot of equivalence class members at the start of a round.
/// Heads and links are 1-based (`0` = end of list), visiting members in
/// ascending node order.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClassMembers {
    pub heads: Vec<u32>,
    pub next: Vec<u32>,
    pub after_heads: Vec<u32>,
    pub after_next: Vec<u32>,
}

impl ClassMembers {
    pub fn reset(&mut self, n: usize) {
        self.heads.clear();
        self.heads.resize(n, 0);
        self.next.resize(n, 0);
        self.after_heads.clear();
        self.after_heads.resize(n, 0);
        self.after_next.resize(n, 0);
    }

    #[inline]
    pub fn first(&self, root: u32) -> u32 {
        self.heads.get(root as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn first_after(&self, root: u32) -> u32 {
        self.after_heads.get(root as usize).copied().unwrap_or(0)
    }
}

/// Per-class-root memo valid while the prover's union count equals the stamped value.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClassMemo {
    at: Vec<u32>,
    val: Vec<i32>,
    aux: Vec<u64>,
}

impl ClassMemo {
    pub fn reset(&mut self, n: usize) {
        self.at.clear();
        self.at.resize(n, 0);
        self.val.resize(n, 0);
        self.aux.resize(n, 0);
    }

    #[inline]
    pub fn get(&self, root: u32, unions: u32) -> Option<(i32, u64)> {
        let idx = root as usize;
        if idx < self.at.len() && self.at[idx] == unions.wrapping_add(1) {
            Some((self.val[idx], self.aux[idx]))
        } else {
            None
        }
    }

    #[inline]
    pub fn put(&mut self, root: u32, unions: u32, val: i32, aux: u64) {
        let idx = root as usize;
        if idx < self.at.len() {
            self.at[idx] = unions.wrapping_add(1);
            self.val[idx] = val;
            self.aux[idx] = aux;
        }
    }
}

/// Helper: converts a slice of `u32` raw node IDs to `VgNodeId`s into `out`.
#[inline]
#[allow(dead_code)]
pub(crate) fn ids_to_vg(ids: &[u32]) -> hi_base::SmallVec<[VgNodeId; 4]> {
    ids.iter().map(|&id| VgNodeId::from_u32(id)).collect()
}

/// Sorted union of two sorted `u32` slices, appended to `out`.
#[inline]
pub(crate) fn append_union_sorted(out: &mut Vec<u32>, a: &[u32], b: &[u32]) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i] < b[j]) {
            out.push(a[i]);
            i += 1;
        } else if i == a.len() || b[j] < a[i] {
            out.push(b[j]);
            j += 1;
        } else {
            out.push(a[i]);
            i += 1;
            j += 1;
        }
    }
}

/// Returns a new sorted `Vec<u32>` holding the union of sorted slices `a` and `b`.
#[inline]
pub(crate) fn union_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    append_union_sorted(&mut out, a, b);
    out
}

/// Advances a generation stamp, clearing `marks` on wraparound.
#[inline]
pub(crate) fn next_stamp(stamp: &mut u32, marks: &mut [u32]) {
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        marks.fill(0);
        *stamp = 1;
    }
}
