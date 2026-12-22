//! Kernel-faithful eBPF map implementations (`Hash`, `Array`, `PercpuHash`,
//! `PercpuArray`, `LruHash`, `Ringbuf`).

use hashbrown::HashMap;

use crate::error::EmuError;

/// Number of CPUs modeled for per-CPU maps and `bpf_get_smp_processor_id`.
pub const BPF_NUM_CPU: usize = 4;

/// Linux errno constants returned negated by eBPF map/ringbuf helpers.
pub const ERRNO_ENOENT: i64 = 2;
pub const ERRNO_E2BIG: i64 = 7;
pub const ERRNO_EAGAIN: i64 = 11;
pub const ERRNO_EFAULT: i64 = 14;
pub const ERRNO_EEXIST: i64 = 17;
pub const ERRNO_EINVAL: i64 = 22;

/// Linux `BPF_MAP_TYPE_*` constants modeled by the VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BpfMapType {
    Hash = 1,
    Array = 2,
    PercpuHash = 5,
    PercpuArray = 6,
    LruHash = 9,
    Ringbuf = 27,
}

impl TryFrom<u32> for BpfMapType {
    type Error = u32;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Hash),
            2 => Ok(Self::Array),
            5 => Ok(Self::PercpuHash),
            6 => Ok(Self::PercpuArray),
            9 => Ok(Self::LruHash),
            27 => Ok(Self::Ringbuf),
            other => Err(other),
        }
    }
}

/// One instantiated eBPF map belonging to a loaded [`crate::bpf::BpfObject`].
#[derive(Debug, Clone)]
pub struct BpfMap {
    pub name: String,
    pub map_type: BpfMapType,
    pub key_size: u32,
    pub value_size: u32,
    pub max_entries: u32,
    index: HashMap<Vec<u8>, usize>,
    keys: Vec<Vec<u8>>,
    values: Vec<Vec<u8>>,
    live: Vec<bool>,
    used: Vec<u64>,
    clock: u64,
    records: Vec<Vec<u8>>,
    ring_used: usize,
}

impl BpfMap {
    /// Creates, validates, and initializes a new eBPF map.
    pub fn new(
        name: impl Into<String>,
        map_type: BpfMapType,
        key_size: u32,
        value_size: u32,
        max_entries: u32,
    ) -> Result<Self, EmuError> {
        let mut m = Self {
            name: name.into(),
            map_type,
            key_size,
            value_size,
            max_entries,
            index: HashMap::new(),
            keys: Vec::new(),
            values: Vec::new(),
            live: Vec::new(),
            used: Vec::new(),
            clock: 0,
            records: Vec::new(),
            ring_used: 0,
        };
        m.check()?;
        m.init();
        Ok(m)
    }

    /// Validates map geometry against kernel rules.
    pub fn check(&self) -> Result<(), EmuError> {
        match self.map_type {
            BpfMapType::Hash | BpfMapType::PercpuHash | BpfMapType::LruHash => {
                if self.key_size == 0 || self.value_size == 0 || self.max_entries == 0 {
                    return Err(EmuError::bpf_map(format!(
                        "{}: a hash map requires non-zero key_size, value_size, and max_entries",
                        self.name
                    )));
                }
            }
            BpfMapType::Array | BpfMapType::PercpuArray => {
                if self.key_size != 4 || self.value_size == 0 || self.max_entries == 0 {
                    return Err(EmuError::bpf_map(format!(
                        "{}: an array map requires 4-byte keys and non-zero value_size and max_entries",
                        self.name
                    )));
                }
            }
            BpfMapType::Ringbuf => {
                if self.key_size != 0
                    || self.value_size != 0
                    || self.max_entries < 4096
                    || !self.max_entries.is_power_of_two()
                {
                    return Err(EmuError::bpf_map(format!(
                        "{}: a ring buffer requires zero key/value sizes and a power-of-two size >= 4096",
                        self.name
                    )));
                }
            }
        }
        if self.value_size > (1 << 16) {
            return Err(EmuError::bpf_map(format!(
                "{}: {}-byte values exceed 64 KiB limit",
                self.name, self.value_size
            )));
        }
        Ok(())
    }

    fn init(&mut self) {
        self.index.clear();
        if self.is_array() {
            let n = self.max_entries as usize;
            let stride = self.value_size as usize * self.cpus();
            self.values = (0..n).map(|_| vec![0u8; stride]).collect();
            self.live = vec![true; n];
            self.keys = vec![Vec::new(); n];
            self.used = vec![0; n];
        }
    }

    /// Reports whether this map is an `Array` or `PercpuArray`.
    #[must_use]
    pub const fn is_array(&self) -> bool {
        matches!(self.map_type, BpfMapType::Array | BpfMapType::PercpuArray)
    }

    /// Number of value slots per element (`BPF_NUM_CPU` for per-CPU maps, else `1`).
    #[must_use]
    pub const fn cpus(&self) -> usize {
        if matches!(
            self.map_type,
            BpfMapType::PercpuArray | BpfMapType::PercpuHash
        ) {
            BPF_NUM_CPU
        } else {
            1
        }
    }

    /// Returns a shared slice of element `elem`'s value on `cpu`.
    #[must_use]
    pub fn value_slice(&self, elem: usize, cpu: usize) -> &[u8] {
        let c = if self.cpus() == 1 { 0 } else { cpu };
        let n = self.value_size as usize;
        &self.values[elem][c * n..(c + 1) * n]
    }

    /// Returns a mutable slice of element `elem`'s value on `cpu`.
    pub fn value_slice_mut(&mut self, elem: usize, cpu: usize) -> &mut [u8] {
        let c = if self.cpus() == 1 { 0 } else { cpu };
        let n = self.value_size as usize;
        &mut self.values[elem][c * n..(c + 1) * n]
    }

    /// Looks up the internal element slot for `key`, updating LRU recency.
    pub(crate) fn find(&mut self, key: &[u8]) -> Option<usize> {
        if self.is_array() {
            if key.len() < 4 {
                return None;
            }
            let idx = u32::from_le_bytes([key[0], key[1], key[2], key[3]]);
            return (idx < self.max_entries).then_some(idx as usize);
        }
        let &elem = self.index.get(key)?;
        self.clock += 1;
        self.used[elem] = self.clock;
        Some(elem)
    }

    /// Updates `key` with `value` on `cpu` (`None` updates all CPUs).
    /// Returns `0` or a negated Linux errno.
    pub(crate) fn update_internal(
        &mut self,
        key: &[u8],
        value: &[u8],
        flags: u64,
        cpu: Option<usize>,
    ) -> i64 {
        if flags > 2 {
            return -ERRNO_EINVAL;
        }
        let found = self.find(key);
        let elem = if self.is_array() {
            match found {
                None => return -ERRNO_E2BIG,
                Some(_) if flags == 1 => return -ERRNO_EEXIST,
                Some(e) => e,
            }
        } else {
            match found {
                Some(_) if flags == 1 => return -ERRNO_EEXIST,
                None if flags == 2 => return -ERRNO_ENOENT,
                Some(e) => e,
                None => {
                    if self.index.len() >= self.max_entries as usize {
                        if self.map_type != BpfMapType::LruHash {
                            return -ERRNO_E2BIG;
                        }
                        self.evict_lru();
                    }
                    let e = self.values.len();
                    let stride = self.value_size as usize * self.cpus();
                    self.values.push(vec![0u8; stride]);
                    self.keys.push(key.to_vec());
                    self.live.push(true);
                    self.clock += 1;
                    self.used.push(self.clock);
                    self.index.insert(key.to_vec(), e);
                    e
                }
            }
        };

        match cpu {
            None => {
                for c in 0..self.cpus() {
                    self.value_slice_mut(elem, c).copy_from_slice(value);
                }
            }
            Some(c) => {
                self.value_slice_mut(elem, c).copy_from_slice(value);
            }
        }
        0
    }

    fn evict_lru(&mut self) {
        let mut victim = None;
        let mut oldest = u64::MAX;
        for &e in self.index.values() {
            if self.used[e] < oldest {
                oldest = self.used[e];
                victim = Some(e);
            }
        }
        if let Some(e) = victim {
            self.remove_slot(e);
        }
    }

    /// Removes slot `e` from the index while preserving backing storage (RCU grace period).
    fn remove_slot(&mut self, e: usize) {
        self.index.remove(&self.keys[e]);
        self.live[e] = false;
    }

    /// Deletes `key` from a hash map. Returns `0` or a negated errno.
    pub(crate) fn delete_internal(&mut self, key: &[u8]) -> i64 {
        if self.is_array() {
            return -ERRNO_EINVAL;
        }
        let Some(e) = self.find(key) else {
            return -ERRNO_ENOENT;
        };
        self.remove_slot(e);
        0
    }

    /// Appends a record to a ring buffer (`8`-byte header + `8`-byte aligned payload).
    /// Returns `0` or `-ERRNO_EAGAIN` if full.
    pub(crate) fn output(&mut self, record: &[u8]) -> i64 {
        let need = 8 + ((record.len() + 7) & !7);
        if self.ring_used + need > self.max_entries as usize {
            return -ERRNO_EAGAIN;
        }
        self.ring_used += need;
        self.records.push(record.to_vec());
        0
    }

    /// User-space lookup on CPU 0 (or the sole value for non-per-CPU maps).
    pub fn lookup(&mut self, key: &[u8]) -> Option<Vec<u8>> {
        self.lookup_cpu(0, key)
    }

    /// User-space lookup on a specific CPU.
    pub fn lookup_cpu(&mut self, cpu: usize, key: &[u8]) -> Option<Vec<u8>> {
        if key.len() != self.key_size as usize
            || self.map_type == BpfMapType::Ringbuf
            || cpu >= BPF_NUM_CPU
        {
            return None;
        }
        let e = self.find(key)?;
        Some(self.value_slice(e, cpu).to_vec())
    }

    /// Encodes a little-endian integer key truncated to `key_size` bytes.
    #[must_use]
    pub fn key_bytes(&self, key: u64) -> Vec<u8> {
        let le = key.to_le_bytes();
        let n = (self.key_size as usize).min(8);
        le[..n].to_vec()
    }

    /// Looks up an 8-byte value at `key`, summing across all CPUs for per-CPU maps.
    pub fn lookup_word(&mut self, key: u64) -> Option<u64> {
        if self.value_size != 8 {
            return None;
        }
        let kb = self.key_bytes(key);
        let mut sum = 0u64;
        let mut found = false;
        for cpu in 0..self.cpus() {
            if let Some(v) = self.lookup_cpu(cpu, &kb) {
                sum = sum.wrapping_add(u64::from_le_bytes(v[..8].try_into().unwrap()));
                found = true;
            }
        }
        found.then_some(sum)
    }

    /// User-space update storing `value` at `key` (on every CPU for per-CPU maps).
    pub fn update(&mut self, key: &[u8], value: &[u8], flags: u64) -> Result<(), EmuError> {
        if key.len() != self.key_size as usize
            || value.len() != self.value_size as usize
            || self.map_type == BpfMapType::Ringbuf
        {
            return Err(EmuError::bpf_map(format!(
                "{}: key or value of the wrong size",
                self.name
            )));
        }
        let r = self.update_internal(key, value, flags, None);
        if r != 0 {
            return Err(EmuError::bpf_map(format!(
                "{}: update: errno {}",
                self.name, -r
            )));
        }
        Ok(())
    }

    /// User-space delete for hash maps.
    pub fn delete(&mut self, key: &[u8]) -> Result<(), EmuError> {
        if key.len() != self.key_size as usize || self.map_type == BpfMapType::Ringbuf {
            return Err(EmuError::bpf_map(format!(
                "{}: key of the wrong size",
                self.name
            )));
        }
        let r = self.delete_internal(key);
        if r != 0 {
            return Err(EmuError::bpf_map(format!(
                "{}: delete: errno {}",
                self.name, -r
            )));
        }
        Ok(())
    }

    /// Number of active keys (`max_entries` for arrays, record count for ring buffers).
    #[must_use]
    pub fn len(&self) -> usize {
        if self.is_array() {
            self.max_entries as usize
        } else if self.map_type == BpfMapType::Ringbuf {
            self.records.len()
        } else {
            self.index.len()
        }
    }

    /// Returns true if the map has zero active entries/records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Records submitted to a ring buffer, oldest first.
    #[must_use]
    pub fn records(&self) -> &[Vec<u8>] {
        &self.records
    }
}
