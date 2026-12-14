// Package passes is the authoritative pass inventory of IMPLEMENTATION.md
// (IMPLEMENTABLE-SPEC.md Appendix A) and the mechanism behind each entry.
//
// passes.json is generated from the document's pass tables by
// `go generate ./internal/passes` and embedded here; a test re-parses the
// document and requires the committed file to match it byte for byte.
// Each pass is then bound to what really implements it on HILANG (registry.go):
// a frontend check re-run on CORE, a CORE mid-end rewrite, a domain analysis
// of the module's trace data, a stage of the native backend, or nothing — in
// which case the pipeline records the pass as declined with its reason.
package passes

//go:generate go run ./gen

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Spec is one pass row of IMPLEMENTATION.md. Every field is read from the
// document.
type Spec struct {
	Name           string `json:"name"`
	Phase          string `json:"phase"` // "frontend" (§4.3) or "midend" (§4.4, §§13–52)
	Section        string `json:"section"`
	Number         int    `json:"number"` // F1…F20; zero for mid-end passes
	Order          int    `json:"order"`  // position in the document
	Consumes       string `json:"consumes"`
	Transformation string `json:"transformation"`
}

// The audited inventory size (IMPLEMENTABLE-SPEC.md Appendix A).
const (
	FrontendCount = 20
	MidendCount   = 510
)

//go:embed passes.json
var passesJSON []byte

// passSpecs is the inventory in document order.
var passSpecs = func() []Spec {
	var specs []Spec
	if err := json.Unmarshal(passesJSON, &specs); err != nil {
		panic("passes: embedded passes.json: " + err.Error())
	}
	slices.SortFunc(specs, func(a, b Spec) int { return a.Order - b.Order })
	return specs
}()

// Counts returns the number of frontend and mid-end passes.
func Counts() (int, int) { return FrontendCount, MidendCount }

// CanonicalJSON renders specs as passes.json: one JSON array sorted by
// name, each object with its keys in sorted order and no insignificant
// whitespace, followed by a newline.
func CanonicalJSON(specs []Spec) ([]byte, error) {
	sorted := slices.Clone(specs)
	slices.SortFunc(sorted, func(a, b Spec) int { return strings.Compare(a.Name, b.Name) })
	objects := make([]map[string]any, len(sorted))
	for i, s := range sorted {
		objects[i] = map[string]any{
			"name": s.Name, "phase": s.Phase, "section": s.Section, "number": s.Number,
			"order": s.Order, "consumes": s.Consumes, "transformation": s.Transformation,
		}
	}
	b, err := json.Marshal(objects)
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

var (
	sectionRE   = regexp.MustCompile(`^(\d+(?:\.\d+)?)\s+(.*)$`)
	nameCellRE  = regexp.MustCompile("^`([a-z][a-z0-9-]*)`$")
	frontNumRE  = regexp.MustCompile(`^F(\d+)$`)
	separatorRE = regexp.MustCompile(`^:?-{3,}:?$`)
	linkRE      = regexp.MustCompile(`\[([^\]]+)\]\([^)]*\)`)
	spaceRE     = regexp.MustCompile(`\s+`)
)

// ExtractSpecs parses the pass tables of IMPLEMENTATION.md as Appendix A
// specifies: the §4.3 rows `| F<n> | `name` | … |`, and the rows of §4.4
// and §§13–52 whose first column is a backtick-quoted pass name in tables
// headed "Pass", "Pass / tool" or "New tool / pass". A name used in two
// sections is qualified with its section so every row has a distinct key.
func ExtractSpecs(doc []byte) ([]Spec, error) {
	lines := strings.Split(strings.ReplaceAll(string(doc), "\r\n", "\n"), "\n")
	var specs []Spec
	section := ""
	table := ""
	seen := map[string]bool{}
	for _, line := range lines {
		if strings.HasPrefix(line, "#") {
			heading := strings.TrimSpace(strings.TrimLeft(line, "#"))
			if m := sectionRE.FindStringSubmatch(heading); m != nil {
				section = m[1]
			}
			table = ""
			continue
		}
		cells := tableCells(line)
		if len(cells) == 0 {
			table = ""
			continue
		}
		if isSeparator(cells) {
			continue
		}
		if isFrontHeader(cells, section) {
			table = "frontend"
			continue
		}
		if isPassHeader(cells, section) {
			table = "midend"
			continue
		}
		switch table {
		case "frontend":
			if len(cells) < 3 {
				continue
			}
			n := frontNumRE.FindStringSubmatch(cells[0])
			name := nameCellRE.FindStringSubmatch(cells[1])
			if n == nil || name == nil {
				continue
			}
			num, err := strconv.Atoi(n[1])
			if err != nil {
				return nil, fmt.Errorf("frontend pass number %q: %w", n[1], err)
			}
			specs = append(specs, Spec{Name: name[1], Phase: "frontend", Section: section, Number: num,
				Order: len(specs), Transformation: plain(cells[2])})
		case "midend":
			if len(cells) < 2 {
				continue
			}
			name := nameCellRE.FindStringSubmatch(cells[0])
			if name == nil || len(cells) == 2 && normalizeHeader(cells[1]) == "mechanism" {
				continue // a two-column table's header row is not a pass row
			}
			key := name[1]
			if seen[key] {
				key += "@" + section
			}
			seen[key] = true
			s := Spec{Name: key, Phase: "midend", Section: section, Order: len(specs)}
			if len(cells) >= 3 {
				s.Consumes, s.Transformation = plain(cells[1]), plain(cells[2])
			} else {
				s.Transformation = plain(cells[1])
			}
			specs = append(specs, s)
		}
	}
	return specs, nil
}

func tableCells(line string) []string {
	if !strings.HasPrefix(line, "|") {
		return nil
	}
	parts := strings.Split(line, "|")
	if len(parts) < 3 {
		return nil
	}
	cells := make([]string, 0, len(parts)-2)
	for _, p := range parts[1 : len(parts)-1] {
		cells = append(cells, strings.TrimSpace(p))
	}
	return cells
}

func isSeparator(cells []string) bool {
	for _, c := range cells {
		if !separatorRE.MatchString(c) {
			return false
		}
	}
	return len(cells) > 0
}

func normalizeHeader(s string) string {
	return spaceRE.ReplaceAllString(strings.ReplaceAll(strings.ToLower(s), "`", ""), " ")
}

func isFrontHeader(cells []string, section string) bool {
	return section == "4.3" && len(cells) >= 2 && cells[0] == "#" && normalizeHeader(cells[1]) == "pass"
}

// isPassHeader recognizes a mid-end pass table header in §4.4 or §§13–52.
func isPassHeader(cells []string, section string) bool {
	major, err := strconv.Atoi(strings.SplitN(section, ".", 2)[0])
	if err != nil || !(section == "4.4" || major >= 13 && major <= 52) {
		return false
	}
	switch normalizeHeader(cells[0]) {
	case "pass", "pass / tool", "new tool / pass":
		return true
	}
	return false
}

func plain(s string) string {
	s = linkRE.ReplaceAllString(s, "$1")
	s = strings.ReplaceAll(s, "`", "")
	return spaceRE.ReplaceAllString(strings.TrimSpace(s), " ")
}

func specByName(name string) (Spec, bool) {
	i := slices.IndexFunc(passSpecs, func(s Spec) bool { return s.Name == name })
	if i < 0 {
		return Spec{}, false
	}
	return passSpecs[i], true
}

// Explain returns the documented consumes/transformation text of a pass.
func Explain(name string) (string, bool) {
	s, ok := specByName(name)
	if !ok {
		return "", false
	}
	if s.Consumes == "" {
		return fmt.Sprintf("§%s: %s", s.Section, s.Transformation), true
	}
	return fmt.Sprintf("§%s: %s → %s", s.Section, s.Consumes, s.Transformation), true
}
