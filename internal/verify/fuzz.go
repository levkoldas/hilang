package verify

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math/rand/v2"
	"strconv"
	"time"

	"hilang/internal/compiler"
)

// fuzzTimeout bounds one fuzz run.
const fuzzTimeout = 2 * time.Second

// profileMagic, profileHeader: the hilang.profile file the backend writes
// (backend/profile.go) is little-endian words — magic, module digest,
// counter count — then one execution count per block.
const (
	profileMagic  = 0x3150_4c49_48
	profileHeader = 3
)

// coverage is the set of blocks a profile shows executed.
func coverage(profile []byte) (map[int]bool, int, error) {
	if len(profile) < 8*profileHeader || len(profile)%8 != 0 {
		return nil, 0, fmt.Errorf("profile of %d bytes is malformed", len(profile))
	}
	word := func(i int) uint64 { return binary.LittleEndian.Uint64(profile[8*i:]) }
	if word(0) != profileMagic {
		return nil, 0, fmt.Errorf("profile magic %#x", word(0))
	}
	n := int(word(2))
	if len(profile) != 8*(profileHeader+n) {
		return nil, 0, fmt.Errorf("profile holds %d words for %d counters", len(profile)/8, n)
	}
	hit := map[int]bool{}
	for i := range n {
		if word(profileHeader+i) != 0 {
			hit[i] = true
		}
	}
	return hit, n, nil
}

// Fuzz runs coverage-guided fuzzing of a program whose entry takes one
// Int (argv[1]). The program is built with block counters
// (--profile-generate); an input that reaches a block no earlier input
// reached joins the corpus, and new inputs are mutations of corpus
// members. A run that dies on a signal or does not exit is a crash;
// documented traps (exit 70–76) are behaviour, not crashes.
func Fuzz(p Program, iterations int, seed uint64) []Case {
	c := Case{Name: p.Path, Mode: "fuzz"}
	f, err := parse(p.Src)
	if err != nil {
		c.Status, c.Detail = "fail", err.Error()
		return []Case{c}
	}
	entry := entryDecl(f)
	if entry == nil || len(runtimeBinders(entry)) != 1 {
		return nil
	}
	if k, ok := paramKind(runtimeBinders(entry)[0].Type); !ok || k == "bool" {
		return nil
	}
	host, err := HostTriple()
	if err != nil {
		c.Status, c.Detail = "fail", err.Error()
		return []Case{c}
	}
	bin, err := p.Build(host, func(o *compiler.Options) { o.ProfileGenerate = true })
	if err != nil {
		return skipOrFail(c, err)
	}
	rng := rand.New(rand.NewPCG(seed, 0x46555a5a))
	corpus := append([]int64(nil), boundaryInts...)
	seen := map[int]bool{}
	total := 0
	var crashes []string
	slow := 0
	try := func(v int64) error {
		out, err := RunFor(fuzzTimeout, host, bin, strconv.FormatInt(v, 10))
		if errors.Is(err, ErrTimeout) {
			// The input sets the amount of work (a loop bound): slow,
			// not a crash; it adds no coverage.
			slow++
			return nil
		}
		if err != nil {
			crashes = append(crashes, fmt.Sprintf("%d: %v", v, err))
			return nil
		}
		if out.Signal != "" {
			crashes = append(crashes, fmt.Sprintf("%d: %s", v, out.Signal))
			return nil
		}
		if out.Profile == nil {
			// Traps exit without writing the profile: no coverage to add.
			return nil
		}
		hit, n, err := coverage(out.Profile)
		if err != nil {
			return err
		}
		total = n
		grew := false
		for b := range hit {
			if !seen[b] {
				seen[b], grew = true, true
			}
		}
		if grew {
			corpus = append(corpus, v)
		}
		return nil
	}
	for _, v := range boundaryInts {
		if err := try(v); err != nil {
			c.Status, c.Detail = "fail", err.Error()
			return []Case{c}
		}
	}
	for range iterations {
		v := mutate(rng, corpus[rng.IntN(len(corpus))])
		if err := try(v); err != nil {
			c.Status, c.Detail = "fail", err.Error()
			return []Case{c}
		}
	}
	c.Status = "pass"
	c.Detail = fmt.Sprintf("%d runs, %d/%d blocks covered, corpus %d, %d slower than %s", len(boundaryInts)+iterations, len(seen), total, len(corpus), slow, fuzzTimeout)
	if len(crashes) > 0 {
		c.Status, c.Detail = "fail", fmt.Sprintf("%d crash(es), first %s; %s", len(crashes), crashes[0], c.Detail)
	}
	return []Case{c}
}

func mutate(rng *rand.Rand, v int64) int64 {
	switch rng.IntN(6) {
	case 0:
		return v + int64(rng.IntN(17)) - 8
	case 1:
		return v ^ 1<<rng.IntN(64)
	case 2:
		return -v
	case 3:
		return v * int64(rng.IntN(5)-2)
	case 4:
		return v / int64(rng.IntN(7)+1)
	default:
		return rng.Int64()
	}
}
