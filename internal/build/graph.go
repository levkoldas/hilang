package build

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"hilang/internal/cbor"
	"hilang/internal/hash"
	"hilang/internal/syntax"
)

// KeyMaterial is everything an action's result depends on. Paths are
// workspace-relative, so the same action in a workspace at another
// location has the same key.
type KeyMaterial struct {
	Inputs   map[string]hash.Hash
	Outputs  []string
	Tools    map[string]hash.Hash
	Env      map[string]string
	Platform Platform
	Flags    map[string]any
}

// Platform is where an action's outputs run: the target triple and the
// resolved CPU features.
type Platform struct {
	Target string   `json:"target"`
	CPU    []string `json:"cpu"`
}

// ActionKey is the action's content address: the BLAKE2b-256 of the
// canonical CBOR of {inputs, outputs, tools, env, platform, flags},
// returned with that encoding.
func ActionKey(k KeyMaterial) (hash.Hash, []byte) {
	cpu := k.Platform.CPU
	if cpu == nil {
		cpu = []string{}
	}
	blob := cbor.EncodeMaps(map[string]any{
		"inputs":   k.Inputs,
		"outputs":  k.Outputs,
		"tools":    k.Tools,
		"env":      k.Env,
		"platform": map[string]any{"target": k.Platform.Target, "cpu": cpu},
		"flags":    k.Flags,
	})
	return hash.Bytes(blob), blob
}

// node is one target with its resolved dependencies.
type node struct {
	rule *Rule
	deps []*node
	// outputs are the files the target produces, workspace-relative.
	outputs []string
}

// resolve orders cfg's targets so that every target follows its
// dependencies; an action's src produced by another target depends on it.
func resolve(cfg *Config) ([]*node, error) {
	nodes := map[string]*node{}
	producer := map[string]string{}
	for _, name := range cfg.Names() {
		r := cfg.Rules[name]
		n := &node{rule: r}
		switch r.Kind {
		case "hi_library":
			n.outputs = []string{r.Name + ".hilib"}
		case "hi_binary":
			n.outputs = []string{r.Name}
		case "hi_test":
			n.outputs = []string{r.Name + ".testlog"}
		case "action":
			n.outputs = append([]string(nil), r.Outs...)
		}
		for _, o := range n.outputs {
			if !filepath.IsLocal(o) {
				return nil, fmt.Errorf("%s: output %q is not inside the workspace", name, o)
			}
			if prev, dup := producer[o]; dup {
				return nil, fmt.Errorf("output %s is declared by %s and %s", o, prev, name)
			}
			producer[o] = name
		}
		nodes[name] = n
	}
	for _, name := range cfg.Names() {
		n := nodes[name]
		seen := map[string]bool{}
		add := func(dep string) error {
			d, ok := nodes[dep]
			if !ok {
				return fmt.Errorf("%s: unknown dependency %q", name, dep)
			}
			if dep == name {
				return fmt.Errorf("%s depends on itself", name)
			}
			if !seen[dep] {
				seen[dep] = true
				n.deps = append(n.deps, d)
			}
			return nil
		}
		for _, label := range n.rule.Deps {
			if err := add(strings.TrimPrefix(label, ":")); err != nil {
				return nil, err
			}
		}
		for _, src := range n.rule.Srcs {
			if p, ok := producer[src]; ok {
				if err := add(p); err != nil {
					return nil, err
				}
			}
		}
	}
	var order []*node
	state := map[*node]int{}
	var visit func(*node) error
	visit = func(n *node) error {
		switch state[n] {
		case 1:
			return fmt.Errorf("dependency cycle through %s", n.rule.Name)
		case 2:
			return nil
		}
		state[n] = 1
		for _, d := range n.deps {
			if err := visit(d); err != nil {
				return err
			}
		}
		state[n] = 2
		order = append(order, n)
		return nil
	}
	for _, name := range cfg.Names() {
		if err := visit(nodes[name]); err != nil {
			return nil, err
		}
	}
	return order, nil
}

// hiSources are the HILANG sources a target compiles against: its own and
// those of the libraries it depends on, transitively, in path order.
func hiSources(n *node) []string {
	set := map[string]bool{}
	var walk func(*node)
	walk = func(n *node) {
		if n.rule.Kind == "action" {
			return
		}
		for _, s := range n.rule.Srcs {
			set[s] = true
		}
		for _, d := range n.deps {
			walk(d)
		}
	}
	walk(n)
	out := make([]string, 0, len(set))
	for s := range set {
		out = append(out, s)
	}
	sort.Strings(out)
	return out
}

// programRoot is the one source among candidates that no source in
// sources imports (module a::b is the file a/b.hi).
func programRoot(name string, candidates []string, sources map[string][]byte) (string, error) {
	imported := map[string]bool{}
	for path, data := range sources {
		f, err := syntax.Parse(data, hash.Bytes(data))
		if err != nil {
			return "", fmt.Errorf("%s: %s: %w", name, path, err)
		}
		for _, d := range f.Decls {
			if d.Kind == syntax.DeclImport {
				imported[filepath.Join(strings.Split(d.Path, "::")...)+".hi"] = true
			}
		}
	}
	var roots []string
	for _, c := range candidates {
		if !imported[filepath.Clean(c)] {
			roots = append(roots, c)
		}
	}
	if len(roots) != 1 {
		return "", fmt.Errorf("%s: %d sources (%s) are not imported by another; a binary needs exactly one program root",
			name, len(roots), strings.Join(roots, ", "))
	}
	return roots[0], nil
}

// readSources reads workspace files by relative path.
func readSources(workspace string, paths []string) (map[string][]byte, error) {
	out := make(map[string][]byte, len(paths))
	for _, p := range paths {
		full, err := workspacePath(workspace, p)
		if err != nil {
			return nil, err
		}
		data, err := os.ReadFile(full)
		if err != nil {
			return nil, err
		}
		out[p] = data
	}
	return out, nil
}
