package verify

import (
	"encoding/binary"
	"fmt"
)

// Errno values the helpers return, negated.
const (
	errnoENOENT = 2
	errnoE2BIG  = 7
	errnoEAGAIN = 11
	errnoEFAULT = 14
	errnoEEXIST = 17
	errnoEINVAL = 22
)

// BPFMap is a map of a loaded object, with the semantics of the kernel's
// map implementations: hash maps hold at most MaxEntries keys (an LRU
// hash evicts the least recently used one), array maps hold MaxEntries
// zero-initialized values indexed by a 32-bit key, per-CPU maps one value
// per CPU, a ring buffer the records programs submit.
type BPFMap struct {
	Name                                 string
	Type, KeySize, ValueSize, MaxEntries uint32
	index                                map[string]int // hash: key → element
	keys                                 [][]byte
	values                               [][]byte // per element: ValueSize bytes per CPU
	live                                 []bool
	used                                 []uint64 // LRU: last use
	clock                                uint64
	records                              [][]byte
	ringUsed                             int
}

func (m *BPFMap) check() error {
	switch m.Type {
	case BPFMapHash, BPFMapPerCPUHash, BPFMapLRUHash:
		if m.KeySize == 0 || m.ValueSize == 0 || m.MaxEntries == 0 {
			return fmt.Errorf("bpf map %s: a hash map has keys, values and entries", m.Name)
		}
	case BPFMapArray, BPFMapPerCPUArray:
		if m.KeySize != 4 || m.ValueSize == 0 || m.MaxEntries == 0 {
			return fmt.Errorf("bpf map %s: an array map has 4-byte keys, values and entries", m.Name)
		}
	case BPFMapRingBuf:
		if m.KeySize != 0 || m.ValueSize != 0 || m.MaxEntries < 4096 || m.MaxEntries&(m.MaxEntries-1) != 0 {
			return fmt.Errorf("bpf map %s: a ring buffer has neither keys nor values and a power-of-two size of at least a page", m.Name)
		}
	default:
		return fmt.Errorf("bpf map %s: map type %d is not modeled", m.Name, m.Type)
	}
	if m.ValueSize > 1<<16 {
		return fmt.Errorf("bpf map %s: %d-byte values", m.Name, m.ValueSize)
	}
	return nil
}

func (m *BPFMap) init() {
	m.index = map[string]int{}
	if m.isArray() {
		for range m.MaxEntries {
			m.values = append(m.values, make([]byte, int(m.ValueSize)*m.cpus()))
			m.live = append(m.live, true)
			m.keys = append(m.keys, nil)
			m.used = append(m.used, 0)
		}
	}
}

func (m *BPFMap) isArray() bool { return m.Type == BPFMapArray || m.Type == BPFMapPerCPUArray }

// cpus is the number of values per element.
func (m *BPFMap) cpus() int {
	if m.Type == BPFMapPerCPUArray || m.Type == BPFMapPerCPUHash {
		return BPFNumCPU
	}
	return 1
}

// value is the value of element e on cpu (CPU 0 for a shared map).
func (m *BPFMap) value(e, cpu int) []byte {
	if m.cpus() == 1 {
		cpu = 0
	}
	n := int(m.ValueSize)
	return m.values[e][cpu*n : (cpu+1)*n]
}

// find is the element holding key.
func (m *BPFMap) find(key []byte) (int, bool) {
	if m.isArray() {
		i := binary.LittleEndian.Uint32(key)
		return int(i), i < m.MaxEntries
	}
	e, ok := m.index[string(key)]
	if ok {
		m.clock++
		m.used[e] = m.clock
	}
	return e, ok
}

// update stores value at key on cpu (every CPU when cpu < 0) under
// flags (BPF_ANY, BPF_NOEXIST, BPF_EXIST); 0 or a negated errno.
func (m *BPFMap) update(key, value []byte, flags uint64, cpu int) int64 {
	if flags > 2 {
		return -errnoEINVAL
	}
	e, ok := m.find(key)
	if m.isArray() {
		switch {
		case !ok:
			return -errnoE2BIG
		case flags == 1:
			return -errnoEEXIST
		}
	} else {
		switch {
		case ok && flags == 1:
			return -errnoEEXIST
		case !ok && flags == 2:
			return -errnoENOENT
		case !ok:
			if len(m.index) >= int(m.MaxEntries) {
				if m.Type != BPFMapLRUHash {
					return -errnoE2BIG
				}
				m.evict()
			}
			e = len(m.values)
			m.values = append(m.values, make([]byte, int(m.ValueSize)*m.cpus()))
			m.keys = append(m.keys, append([]byte(nil), key...))
			m.live = append(m.live, true)
			m.clock++
			m.used = append(m.used, m.clock)
			m.index[string(key)] = e
		}
	}
	if cpu < 0 {
		for c := range m.cpus() {
			copy(m.value(e, c), value)
		}
	} else {
		copy(m.value(e, cpu), value)
	}
	return 0
}

// evict removes an LRU hash map's least recently used key.
func (m *BPFMap) evict() {
	victim, oldest := -1, ^uint64(0)
	for _, e := range m.index {
		if m.used[e] < oldest {
			victim, oldest = e, m.used[e]
		}
	}
	m.remove(victim)
}

// remove deletes element e; its storage stays valid for the pointers a
// running program holds (the kernel frees it after an RCU grace period).
func (m *BPFMap) remove(e int) {
	delete(m.index, string(m.keys[e]))
	m.live[e] = false
}

// delete removes key; 0 or a negated errno.
func (m *BPFMap) delete(key []byte) int64 {
	if m.isArray() {
		return -errnoEINVAL
	}
	e, ok := m.find(key)
	if !ok {
		return -errnoENOENT
	}
	m.remove(e)
	return 0
}

// output appends a ring buffer record: 0, or −EAGAIN when it does not
// fit (records take an 8-byte header and are padded to 8 bytes; the
// model has no consumer, so the space is never reclaimed).
func (m *BPFMap) output(record []byte) int64 {
	need := 8 + (len(record)+7)&^7
	if m.ringUsed+need > int(m.MaxEntries) {
		return -errnoEAGAIN
	}
	m.ringUsed += need
	m.records = append(m.records, append([]byte(nil), record...))
	return 0
}

// Lookup is the value at key (CPU 0's for a per-CPU map).
func (m *BPFMap) Lookup(key []byte) ([]byte, bool) { return m.LookupCPU(0, key) }

// LookupCPU is cpu's value at key.
func (m *BPFMap) LookupCPU(cpu int, key []byte) ([]byte, bool) {
	if len(key) != int(m.KeySize) || m.Type == BPFMapRingBuf || cpu < 0 || cpu >= BPFNumCPU {
		return nil, false
	}
	e, ok := m.find(key)
	if !ok {
		return nil, false
	}
	return append([]byte(nil), m.value(e, cpu)...), true
}

// Key encodes the word key as the map's key bytes (little-endian).
func (m *BPFMap) Key(key uint64) []byte {
	b := binary.LittleEndian.AppendUint64(nil, key)
	return b[:min(int(m.KeySize), 8)]
}

// LookupWord is the 8-byte value at the word key, summed over the CPUs
// for a per-CPU map.
func (m *BPFMap) LookupWord(key uint64) (uint64, bool) {
	if m.ValueSize != 8 {
		return 0, false
	}
	sum, found := uint64(0), false
	for cpu := range m.cpus() {
		v, ok := m.LookupCPU(cpu, m.Key(key))
		if ok {
			sum += binary.LittleEndian.Uint64(v)
			found = true
		}
	}
	return sum, found
}

// Update stores value at key from user space, on every CPU of a per-CPU
// map.
func (m *BPFMap) Update(key, value []byte, flags uint64) error {
	if len(key) != int(m.KeySize) || len(value) != int(m.ValueSize) || m.Type == BPFMapRingBuf {
		return fmt.Errorf("bpf map %s: key or value of the wrong size", m.Name)
	}
	if r := m.update(key, value, flags, -1); r != 0 {
		return fmt.Errorf("bpf map %s: update: errno %d", m.Name, -r)
	}
	return nil
}

// Len is the number of keys of a hash map (MaxEntries for an array).
func (m *BPFMap) Len() int {
	if m.isArray() {
		return int(m.MaxEntries)
	}
	return len(m.index)
}

// Records are the records submitted to a ring buffer, oldest first.
func (m *BPFMap) Records() [][]byte { return m.records }
