package toolkit

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

type cgraOp struct {
	name     string
	resource string
	dep      int
}

var cgraOpRE = regexp.MustCompile(`(?m)(?:perform\s+)?\bcgra\s*\(\s*"?([A-Za-z_]\w*)"?\s*,\s*"?((?:mem|alu|mul))"?\s*,\s*(-?\d+)\s*\)`)
var cgraCapacity = map[string]int{"mem": 2, "alu": 4, "mul": 2}

func parseCGRALoop(src string) ([]cgraOp, error) {
	var ops []cgraOp
	for _, m := range cgraOpRE.FindAllStringSubmatch(src, -1) {
		dep, err := strconv.Atoi(m[3])
		if err != nil {
			return nil, err
		}
		if dep < 0 || dep > 64 {
			return nil, fmt.Errorf("cgra dependency distance %d out of range", dep)
		}
		ops = append(ops, cgraOp{name: strings.Trim(m[1], `"`), resource: m[2], dep: dep})
	}
	return ops, nil
}

// simulateCGRASchedule computes a deterministic modulo schedule. It returns
// evidence lines plus the initiation interval and scheduled operation count.
func simulateCGRASchedule(src string) ([]string, int, int, bool, error) {
	ops, err := parseCGRALoop(src)
	if err != nil {
		return nil, 0, 0, false, err
	}
	if len(ops) == 0 {
		return nil, 0, 0, false, nil
	}
	usage := map[string]int{}
	recMII := 1
	for _, op := range ops {
		usage[op.resource]++
		if op.dep > recMII {
			recMII = op.dep
		}
	}
	resMII := 1
	for resource, count := range usage {
		capacity := cgraCapacity[resource]
		if need := (count + capacity - 1) / capacity; need > resMII {
			resMII = need
		}
	}
	ii := resMII
	if recMII > ii {
		ii = recMII
	}
	slotCount := map[string]int{}
	var out []string
	for i, op := range ops {
		cycle := i % ii
		key := fmt.Sprintf("%s:%d", op.resource, cycle)
		pe := slotCount[key] % cgraCapacity[op.resource]
		slotCount[key]++
		out = append(out, fmt.Sprintf("%s@PE%d,c%d", op.name, pe, cycle))
	}
	out = append(out, fmt.Sprintf("II=%d", ii))
	return out, ii, len(ops), true, nil
}

func cgraEvidence(path string, lines []string) string {
	return path + ": " + strings.Join(lines, " ")
}
