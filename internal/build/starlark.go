package build

import (
	_ "embed"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"go.starlark.net/starlark"
	"go.starlark.net/syntax"

	"hilang/internal/pkgs"
)

//go:embed prelude/hi.bzl
var preludeHi string

// stdRepo is the embedded repository of the rule prelude.
const stdRepo = "std"

// preludeModules are the files of the embedded @std repository.
var preludeModules = map[string]string{"rules/hi.bzl": preludeHi}

// Rule is one target declared in a BUILD file.
type Rule struct {
	Kind    string            `json:"kind"` // hi_library, hi_binary, hi_test, action
	Name    string            `json:"name"`
	Srcs    []string          `json:"srcs"`
	Deps    []string          `json:"deps"`
	Outs    []string          `json:"outs,omitempty"`
	Cmd     []string          `json:"cmd,omitempty"`
	Env     map[string]string `json:"env,omitempty"`
	Solver  string            `json:"solver,omitempty"`
	Target  string            `json:"target,omitempty"`
	CPU     string            `json:"cpu,omitempty"`
	Opt     int               `json:"opt"`
	Budgets map[string]string `json:"budgets,omitempty"`
	// Link are the C objects and archives (.a) a binary links (hic
	// --link): workspace paths, or outputs of the rule's deps.
	Link []string `json:"link,omitempty"`
}

// Config is the evaluated BUILD file: its targets by name.
type Config struct {
	Path  string
	Rules map[string]*Rule
}

// Names are the targets in name order.
func (c *Config) Names() []string {
	names := make([]string, 0, len(c.Rules))
	for n := range c.Rules {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// LoadConfig evaluates the BUILD file at path with Starlark. A load label
// names a file of a repository: "@std//rules:hi.bzl" the embedded rule
// prelude, "@name//dir:file.bzl" a file of package name, which the
// loading repository's manifest must require (graph, nil without
// packages); "//dir:file.bzl" a file from the root of the loading file's
// own repository (the workspace for the BUILD file), and "file.bzl" one
// beside the loading file. Besides the rules, BUILD files may declare a
// generic sandboxed command with action(name, srcs, outs, cmd, env).
func LoadConfig(path string, graph *pkgs.Graph) (*Config, error) {
	src, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	root := filepath.Dir(path)
	cfg := &Config{Path: path, Rules: map[string]*Rule{}}
	declare := func(r *Rule) error {
		if r.Name == "" || strings.ContainsAny(r.Name, ":/") {
			return fmt.Errorf("invalid target name %q", r.Name)
		}
		if _, dup := cfg.Rules[r.Name]; dup {
			return fmt.Errorf("target %q declared twice", r.Name)
		}
		cfg.Rules[r.Name] = r
		return nil
	}
	ruleBuiltin := starlark.NewBuiltin("_hi_rule", func(_ *starlark.Thread, b *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
		if len(args) != 1 {
			return nil, fmt.Errorf("%s: want the rule kind", b.Name())
		}
		kind, ok := starlark.AsString(args[0])
		if !ok {
			return nil, fmt.Errorf("%s: rule kind is not a string", b.Name())
		}
		r, err := ruleFromKwargs(kind, kwargs)
		if err != nil {
			return nil, err
		}
		return starlark.None, declare(r)
	})
	actionBuiltin := starlark.NewBuiltin("action", func(_ *starlark.Thread, b *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
		if len(args) != 0 {
			return nil, fmt.Errorf("%s: arguments must be named", b.Name())
		}
		r, err := ruleFromKwargs("action", kwargs)
		if err != nil {
			return nil, err
		}
		return starlark.None, declare(r)
	})

	type entry struct {
		globals starlark.StringDict
		err     error
	}
	loaded := map[bzlFile]*entry{}
	files := map[*starlark.Thread]bzlFile{}
	opts := &syntax.FileOptions{}
	var load func(thread *starlark.Thread, label string) (starlark.StringDict, error)
	load = func(thread *starlark.Thread, label string) (starlark.StringDict, error) {
		file, err := resolveLabel(files[thread], label, graph)
		if err != nil {
			return nil, err
		}
		if e, ok := loaded[file]; ok {
			if e == nil {
				return nil, fmt.Errorf("load cycle through %s", file)
			}
			return e.globals, e.err
		}
		loaded[file] = nil
		var source string
		predeclared := starlark.StringDict{}
		switch file.repo {
		case stdRepo:
			text, ok := preludeModules[file.rel]
			if !ok {
				return nil, fmt.Errorf("load %q: @std has no file %s", label, file.rel)
			}
			source = text
			predeclared["_hi_rule"] = ruleBuiltin
		case "":
			full, err := workspacePath(root, filepath.FromSlash(file.rel))
			if err != nil {
				return nil, err
			}
			data, err := os.ReadFile(full)
			if err != nil {
				return nil, err
			}
			source = string(data)
		default:
			data, ok := graph.Selected[file.repo].Files[file.rel]
			if !ok {
				return nil, fmt.Errorf("load %q: package %s has no file %s", label, file.repo, file.rel)
			}
			source = string(data)
		}
		child := &starlark.Thread{Name: file.String(), Load: load}
		files[child] = file
		globals, err := starlark.ExecFileOptions(opts, child, file.String(), source, predeclared)
		loaded[file] = &entry{globals, err}
		return globals, err
	}
	thread := &starlark.Thread{Name: path, Load: load}
	files[thread] = bzlFile{rel: filepath.Base(path)}
	if _, err := starlark.ExecFileOptions(opts, thread, path, src, starlark.StringDict{"action": actionBuiltin}); err != nil {
		return nil, err
	}
	return cfg, nil
}

// bzlFile is a Starlark file: its repository ("" for the workspace, std
// for the embedded prelude, else a package name) and its slash-separated
// path from the repository root.
type bzlFile struct {
	repo, rel string
}

func (f bzlFile) String() string { return "@" + f.repo + "//" + f.rel }

// resolveLabel is the file a load label in from names. Only the packages
// from's repository requires are visible to it.
func resolveLabel(from bzlFile, label string, graph *pkgs.Graph) (bzlFile, error) {
	to := bzlFile{repo: from.repo}
	var rel string
	switch {
	case strings.HasPrefix(label, "@"):
		repo, rest, ok := strings.Cut(label[1:], "//")
		if !ok {
			return to, fmt.Errorf("load %q: want @repository//package:file", label)
		}
		to.repo, rel = repo, rest
	case strings.HasPrefix(label, "//"):
		rel = label[2:]
	default:
		rel = path.Join(path.Dir(from.rel), strings.TrimPrefix(label, ":"))
	}
	rel = strings.TrimPrefix(strings.Replace(rel, ":", "/", 1), "/")
	if !filepath.IsLocal(rel) {
		return to, fmt.Errorf("load %q: path %s leaves its repository", label, rel)
	}
	to.rel = path.Clean(rel)
	if to.repo == stdRepo || to.repo == from.repo {
		return to, nil
	}
	var visible []string
	switch {
	case graph == nil:
	case from.repo == "":
		visible = graph.Root
	case from.repo != stdRepo:
		visible = graph.Selected[from.repo].Requires
	}
	if !slices.Contains(visible, to.repo) {
		return to, fmt.Errorf("load %q: unknown repository @%s (no package %s is required by %s)", label, to.repo, to.repo, from)
	}
	return to, nil
}

func ruleFromKwargs(kind string, kwargs []starlark.Tuple) (*Rule, error) {
	r := &Rule{Kind: kind}
	allowed := map[string]bool{"name": true}
	switch kind {
	case "hi_library":
		for _, k := range []string{"srcs", "deps", "solver", "budgets"} {
			allowed[k] = true
		}
	case "hi_binary", "hi_test":
		for _, k := range []string{"srcs", "deps", "target", "cpu", "opt", "solver", "link"} {
			allowed[k] = true
		}
	case "action":
		for _, k := range []string{"srcs", "deps", "outs", "cmd", "env"} {
			allowed[k] = true
		}
	default:
		return nil, fmt.Errorf("unknown rule kind %q", kind)
	}
	for _, kv := range kwargs {
		key := string(kv[0].(starlark.String))
		if !allowed[key] {
			return nil, fmt.Errorf("%s: unexpected attribute %q", kind, key)
		}
		var err error
		switch key {
		case "name":
			r.Name, err = str(kind, key, kv[1])
		case "solver":
			r.Solver, err = str(kind, key, kv[1])
		case "target":
			r.Target, err = str(kind, key, kv[1])
		case "cpu":
			r.CPU, err = str(kind, key, kv[1])
		case "srcs":
			r.Srcs, err = strList(kind, key, kv[1])
		case "deps":
			r.Deps, err = strList(kind, key, kv[1])
		case "outs":
			r.Outs, err = strList(kind, key, kv[1])
		case "link":
			r.Link, err = strList(kind, key, kv[1])
		case "cmd":
			r.Cmd, err = strList(kind, key, kv[1])
		case "env":
			r.Env, err = strDict(kind, key, kv[1])
		case "budgets":
			r.Budgets, err = strDict(kind, key, kv[1])
		case "opt":
			var n int
			if n, err = starlark.AsInt32(kv[1]); err == nil && (n < 0 || n > 4) {
				err = fmt.Errorf("opt %d is not 0..4", n)
			}
			r.Opt = n
		}
		if err != nil {
			return nil, fmt.Errorf("%s %s: %w", kind, key, err)
		}
	}
	if kind == "action" && (len(r.Cmd) == 0 || len(r.Outs) == 0) {
		return nil, fmt.Errorf("action %q needs cmd and outs", r.Name)
	}
	return r, nil
}

func str(kind, key string, v starlark.Value) (string, error) {
	s, ok := starlark.AsString(v)
	if !ok {
		return "", fmt.Errorf("want a string, got %s", v.Type())
	}
	return s, nil
}

func strList(kind, key string, v starlark.Value) ([]string, error) {
	l, ok := v.(*starlark.List)
	if !ok {
		return nil, fmt.Errorf("want a list of strings, got %s", v.Type())
	}
	out := make([]string, 0, l.Len())
	for i := range l.Len() {
		s, ok := starlark.AsString(l.Index(i))
		if !ok {
			return nil, fmt.Errorf("item %d is %s, not a string", i, l.Index(i).Type())
		}
		out = append(out, s)
	}
	return out, nil
}

func strDict(kind, key string, v starlark.Value) (map[string]string, error) {
	d, ok := v.(*starlark.Dict)
	if !ok {
		return nil, fmt.Errorf("want a dict of strings, got %s", v.Type())
	}
	out := make(map[string]string, d.Len())
	for _, item := range d.Items() {
		k, ok1 := starlark.AsString(item[0])
		val, ok2 := starlark.AsString(item[1])
		if !ok1 || !ok2 {
			return nil, fmt.Errorf("entries must map strings to strings")
		}
		out[k] = val
	}
	return out, nil
}
