// Package pkgs implements HILANG packages: manifests, minimal version
// selection, fetching and vendoring, hi.lock pins, and the discovery the
// compiler and the editor use to resolve a workspace's packages offline.
package pkgs

import (
	"context"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"go.starlark.net/starlark"
	"go.starlark.net/syntax"

	"hilang/internal/blobstore"
	"hilang/internal/cbor"
	"hilang/internal/hash"
	hisyntax "hilang/internal/syntax"
	"hilang/std"
)

// Packages. A package is a tree of HILANG modules with a manifest, hi.pkg,
// at its root. Its name is one identifier and owns that module namespace:
// package geom provides module geom (the file geom.hi) and every module
// geom::a::b (geom/a/b.hi), laid out as on a module path, and no other
// package or workspace source may define a module under it. A manifest
// names its package and version and requires other packages, each at a
// minimum semantic version from one source:
//
//	package(name = "app", version = "0.1.0")
//	require(name = "geom", version = "1.2.0", path = "../geom")
//	require(name = "json", version = "2.1.0", url = "https://…/json-2.1.0.tar.gz",
//	        sha256 = "…", strip_prefix = "json-2.1.0")
//	require(name = "fmt", version = "0.3.1", git = "https://…/fmt.git", commit = "4f2a…")
//
// Resolution is minimal version selection (Go modules): every version the
// requirement graph reaches is read, and each package resolves to the
// highest version required of it, which every requirer accepts because a
// requirement is a lower bound within one compatibility line (equal major
// versions; equal minor versions below 1.0.0). Sources are a directory
// relative to the requiring local package, a git commit (a full object
// id, never a branch or tag), or an HTTP(S) archive (tar, tar.gz or zip)
// pinned by its SHA-256. Fetched trees are vendored into the build's CAS
// under their tree digest — the BLAKE2b-256 of the canonical CBOR map from
// each file's path to its digest — and hi.lock pins every version read to
// that digest: a pinned package is taken from the CAS without fetching,
// and fetched bytes that differ from the pin fail the build. Local (path)
// packages are part of the workspace: their digests are recorded and
// checked by --verify-lock like workspace sources.
//
// The workspace manifest may also configure the workspace with one
// workspace() call: cache names the store directory, relative to the
// manifest's directory or absolute (default .hicache). hibuild keeps its
// CAS, action cache and provenance there and vendors fetched packages into
// its CAS, and hic, hils and hiprov read them from it. A required
// package's workspace() configures only its own workspace and is ignored
// where it is required.
//
// A package's modules may import only the standard library, its own
// modules and those of the packages its manifest requires; the workspace's
// sources may import the packages the workspace manifest requires.

// ManifestFile is the package manifest at the root of a package and of a
// workspace that requires packages.
const ManifestFile = "hi.pkg"

// Version is a semantic version (semver.org 2.0.0) without build metadata.
type Version struct {
	Major, Minor, Patch uint64
	Pre                 []string
}

var (
	versionRE     = regexp.MustCompile(`^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$`)
	packageNameRE = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)
	commitRE      = regexp.MustCompile(`^(?:[0-9a-f]{40}|[0-9a-f]{64})$`)
	sha256RE      = regexp.MustCompile(`^[0-9a-f]{64}$`)
)

// ParseVersion parses MAJOR.MINOR.PATCH[-PRERELEASE].
func ParseVersion(s string) (Version, error) {
	m := versionRE.FindStringSubmatch(s)
	if m == nil {
		return Version{}, fmt.Errorf("version %q is not MAJOR.MINOR.PATCH[-PRERELEASE]", s)
	}
	var v Version
	for i, p := range []*uint64{&v.Major, &v.Minor, &v.Patch} {
		n, err := strconv.ParseUint(m[i+1], 10, 64)
		if err != nil {
			return Version{}, fmt.Errorf("version %q: %w", s, err)
		}
		*p = n
	}
	if m[4] != "" {
		v.Pre = strings.Split(m[4], ".")
		for _, id := range v.Pre {
			if len(id) > 1 && id[0] == '0' && isNumeric(id) {
				return Version{}, fmt.Errorf("version %q: numeric pre-release identifier %q has a leading zero", s, id)
			}
		}
	}
	return v, nil
}

func isNumeric(s string) bool {
	for _, c := range s {
		if c < '0' || c > '9' {
			return false
		}
	}
	return s != ""
}

func (v Version) String() string {
	s := fmt.Sprintf("%d.%d.%d", v.Major, v.Minor, v.Patch)
	if len(v.Pre) > 0 {
		s += "-" + strings.Join(v.Pre, ".")
	}
	return s
}

// Compare orders versions by semver precedence.
func (v Version) Compare(w Version) int {
	if c := cmpUint(v.Major, w.Major); c != 0 {
		return c
	}
	if c := cmpUint(v.Minor, w.Minor); c != 0 {
		return c
	}
	if c := cmpUint(v.Patch, w.Patch); c != 0 {
		return c
	}
	switch {
	case len(v.Pre) == 0 && len(w.Pre) == 0:
		return 0
	case len(v.Pre) == 0:
		return 1
	case len(w.Pre) == 0:
		return -1
	}
	for i := 0; i < len(v.Pre) && i < len(w.Pre); i++ {
		a, b := v.Pre[i], w.Pre[i]
		an, bn := isNumeric(a), isNumeric(b)
		var c int
		switch {
		case an && bn:
			x, _ := strconv.ParseUint(a, 10, 64)
			y, _ := strconv.ParseUint(b, 10, 64)
			c = cmpUint(x, y)
		case an:
			c = -1
		case bn:
			c = 1
		default:
			c = strings.Compare(a, b)
		}
		if c != 0 {
			return c
		}
	}
	return cmpUint(uint64(len(v.Pre)), uint64(len(w.Pre)))
}

func cmpUint(a, b uint64) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// compatible reports whether v and w are on one compatibility line: the
// same major version, or below 1.0.0 the same minor version.
func (v Version) compatible(w Version) bool {
	if v.Major != w.Major {
		return false
	}
	return v.Major > 0 || v.Minor == w.Minor
}

// Source is where a required package version comes from: exactly one of
// a local directory (Path), a git commit (Git, Commit) or an archive
// (URL, SHA256, StripPrefix).
type Source struct {
	Path        string
	Git, Commit string
	URL, SHA256 string
	StripPrefix string
}

// Requirement is one require() of a manifest.
type Requirement struct {
	Name    string
	Version Version
	Source  Source
}

// Manifest is a parsed hi.pkg.
type Manifest struct {
	Name     string
	Version  Version
	Requires []Requirement
	// Cache is the store directory workspace() names, as written; empty
	// when the manifest names none.
	Cache string
}

// ParseManifest evaluates a hi.pkg file (path names it in errors). The
// manifest is Starlark without load(): one package() call, any number of
// require() calls and at most one workspace() call.
func ParseManifest(path string, src []byte) (*Manifest, error) {
	m := &Manifest{}
	declared := false
	pkg := starlark.NewBuiltin("package", func(_ *starlark.Thread, b *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
		var name, version string
		if err := starlark.UnpackArgs(b.Name(), args, kwargs, "name", &name, "version", &version); err != nil {
			return nil, err
		}
		if declared {
			return nil, fmt.Errorf("package() is called twice")
		}
		declared = true
		if err := checkPackageName(name); err != nil {
			return nil, err
		}
		v, err := ParseVersion(version)
		if err != nil {
			return nil, err
		}
		m.Name, m.Version = name, v
		return starlark.None, nil
	})
	req := starlark.NewBuiltin("require", func(_ *starlark.Thread, b *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
		var name, version string
		var s Source
		if err := starlark.UnpackArgs(b.Name(), args, kwargs, "name", &name, "version", &version,
			"path?", &s.Path, "git?", &s.Git, "commit?", &s.Commit,
			"url?", &s.URL, "sha256?", &s.SHA256, "strip_prefix?", &s.StripPrefix); err != nil {
			return nil, err
		}
		if err := checkPackageName(name); err != nil {
			return nil, err
		}
		v, err := ParseVersion(version)
		if err != nil {
			return nil, fmt.Errorf("require %s: %w", name, err)
		}
		if err := s.check(); err != nil {
			return nil, fmt.Errorf("require %s: %w", name, err)
		}
		for _, r := range m.Requires {
			if r.Name == name {
				return nil, fmt.Errorf("%s is required twice", name)
			}
		}
		m.Requires = append(m.Requires, Requirement{Name: name, Version: v, Source: s})
		return starlark.None, nil
	})
	configured := false
	ws := starlark.NewBuiltin("workspace", func(_ *starlark.Thread, b *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
		var cache string
		if err := starlark.UnpackArgs(b.Name(), args, kwargs, "cache", &cache); err != nil {
			return nil, err
		}
		if configured {
			return nil, fmt.Errorf("workspace() is called twice")
		}
		configured = true
		if cache == "" {
			return nil, fmt.Errorf("workspace cache is empty; omit workspace() for the default %s", DefaultCache)
		}
		m.Cache = cache
		return starlark.None, nil
	})
	thread := &starlark.Thread{Name: path}
	if _, err := starlark.ExecFileOptions(&syntax.FileOptions{}, thread, path, src, starlark.StringDict{"package": pkg, "require": req, "workspace": ws}); err != nil {
		return nil, err
	}
	if !declared {
		return nil, fmt.Errorf("%s: no package() declaration", path)
	}
	for _, r := range m.Requires {
		if r.Name == m.Name {
			return nil, fmt.Errorf("%s: package %s requires itself", path, m.Name)
		}
	}
	return m, nil
}

func checkPackageName(name string) error {
	if !packageNameRE.MatchString(name) {
		return fmt.Errorf("package name %q is not an identifier of lowercase letters, digits and _", name)
	}
	if name+"::" == std.Prefix {
		return fmt.Errorf("package name %s is reserved for the standard library", name)
	}
	return nil
}

func (s Source) check() error {
	kinds := 0
	for _, set := range []bool{s.Path != "", s.Git != "", s.URL != ""} {
		if set {
			kinds++
		}
	}
	switch {
	case kinds != 1:
		return fmt.Errorf("name exactly one source: path, git (with commit) or url (with sha256)")
	case s.Path != "":
		if s.Commit != "" || s.SHA256 != "" || s.StripPrefix != "" {
			return fmt.Errorf("a path source takes no commit, sha256 or strip_prefix")
		}
		if filepath.IsAbs(s.Path) {
			return fmt.Errorf("path %q is absolute; name the directory relative to the manifest", s.Path)
		}
	case s.Git != "":
		if !commitRE.MatchString(s.Commit) {
			return fmt.Errorf("git source %s needs commit, a full lowercase object id (branches and tags move)", s.Git)
		}
		if s.SHA256 != "" || s.StripPrefix != "" {
			return fmt.Errorf("a git source takes no sha256 or strip_prefix")
		}
	default:
		if !strings.HasPrefix(s.URL, "https://") && !strings.HasPrefix(s.URL, "http://") {
			return fmt.Errorf("archive url %q is not http(s)", s.URL)
		}
		if !sha256RE.MatchString(s.SHA256) {
			return fmt.Errorf("archive %s needs sha256, its 64-digit lowercase SHA-256", s.URL)
		}
		if s.Commit != "" {
			return fmt.Errorf("an archive source takes no commit")
		}
		if s.StripPrefix != "" && !filepath.IsLocal(s.StripPrefix) {
			return fmt.Errorf("strip_prefix %q is not a relative path", s.StripPrefix)
		}
	}
	return nil
}

// Package is one package version a resolution read.
type Package struct {
	Name    string
	Version Version
	// Source is the canonical source: path:<workspace-relative dir>,
	// git:<url>@<commit> or archive:<url>#sha256=<hex>[&strip_prefix=<p>].
	Source string
	// Digest is the tree digest of Files.
	Digest hash.Hash
	// Requires are the names of the packages its manifest requires.
	Requires []string
	// Files is the package tree by slash-separated relative path.
	Files map[string][]byte
	// dir is a path package's directory; empty for a fetched one.
	dir      string
	manifest *Manifest
}

func (p *Package) local() bool { return strings.HasPrefix(p.Source, "path:") }

// Pin is a package version pinned in hi.lock.
type Pin struct {
	Name     string    `json:"name"`
	Version  string    `json:"version"`
	Source   string    `json:"source"`
	Digest   hash.Hash `json:"digest"`
	Selected bool      `json:"selected"`
	Requires []string  `json:"requires"`
}

// Graph is a resolved package graph.
type Graph struct {
	// Selected maps each package name to the version minimal version
	// selection chose.
	Selected map[string]*Package
	// Root are the packages the workspace manifest requires.
	Root []string
	// read are all versions resolution read, selected or not.
	read []*Package
	// stamps are the local files and directories resolution read, with
	// what they were when it read them.
	stamps map[string]stamp
}

// stamp is what a file or directory was when resolution read it.
type stamp struct {
	size    int64
	modTime int64
	mode    os.FileMode
	exists  bool
}

func stampOf(path string) stamp {
	info, err := os.Stat(path)
	if err != nil {
		return stamp{}
	}
	return stamp{size: info.Size(), modTime: info.ModTime().UnixNano(), mode: info.Mode(), exists: true}
}

// stamp records the local file or directory path as read now.
func (ps *Graph) stamp(path string) {
	if ps.stamps == nil {
		ps.stamps = map[string]stamp{}
	}
	ps.stamps[path] = stampOf(path)
}

// current reports whether every local file and directory the resolution
// read is unchanged.
func (ps *Graph) current() bool {
	for path, st := range ps.stamps {
		if stampOf(path) != st {
			return false
		}
	}
	return true
}

// Root is where a resolved package's files are read: a local package's
// directory, or a fetched package's tree.
type Root struct {
	Dir   string
	Files map[string][]byte
}

// ReadFile reads the file at slash-separated path rel under the root,
// returning it with the name diagnostics give it: its path on disk, or
// FetchedFile(pkg, rel) for a fetched one.
func (r Root) ReadFile(pkg, rel string) ([]byte, string, error) {
	if r.Dir != "" {
		name := filepath.Join(r.Dir, filepath.FromSlash(rel))
		data, err := os.ReadFile(name)
		return data, name, err
	}
	data, ok := r.Files[rel]
	if !ok {
		return nil, "", fmt.Errorf("package %s has no file %s: %w", pkg, rel, fs.ErrNotExist)
	}
	return data, FetchedFile(pkg, rel), nil
}

// FetchedFile is the name of the file at slash-separated path rel of the
// fetched package pkg: @pkg//rel. No path on disk is spelled so, as a
// cleaned path has no empty element.
func FetchedFile(pkg, rel string) string { return "@" + pkg + "//" + rel }

// SplitFetchedFile is the package and path of a FetchedFile name.
func SplitFetchedFile(name string) (pkg, rel string, ok bool) {
	rest, ok := strings.CutPrefix(name, "@")
	if !ok {
		return "", "", false
	}
	return strings.Cut(rest, "//")
}

// Roots are the selected packages' roots by name.
func (ps *Graph) Roots() map[string]Root {
	out := make(map[string]Root, len(ps.Selected))
	for name, p := range ps.Selected {
		if p.dir != "" {
			out[name] = Root{Dir: p.dir}
		} else {
			out[name] = Root{Files: p.Files}
		}
	}
	return out
}

// Pins are the hi.lock entries of every package version read, in name
// then version order.
func (ps *Graph) Pins() []Pin {
	out := make([]Pin, 0, len(ps.read))
	for _, p := range ps.read {
		lp := Pin{Name: p.Name, Version: p.Version.String(), Source: p.Source, Digest: p.Digest, Requires: []string{}}
		if ps.Selected[p.Name] == p {
			lp.Selected = true
			lp.Requires = slices.Clone(p.Requires)
		}
		out = append(out, lp)
	}
	return out
}

// Owner is the selected package owning module path (a::b), if any.
func (ps *Graph) Owner(module string) *Package {
	first, _, _ := strings.Cut(module, "::")
	return ps.Selected[first]
}

// ModuleFiles are the module sources of the named packages and of every
// package they require, transitively: package name → path → bytes.
func (ps *Graph) ModuleFiles(names []string) map[string]map[string][]byte {
	out := map[string]map[string][]byte{}
	var walk func(string)
	walk = func(name string) {
		if _, done := out[name]; done {
			return
		}
		p := ps.Selected[name]
		out[name] = p.modules()
		for _, r := range p.Requires {
			walk(r)
		}
	}
	for _, n := range names {
		walk(n)
	}
	return out
}

// modules are p's module sources: name.hi and name/**.hi.
func (p *Package) modules() map[string][]byte {
	out := map[string][]byte{}
	for path, data := range p.Files {
		if isModuleFile(p.Name, path) {
			out[path] = data
		}
	}
	return out
}

func isModuleFile(pkg, path string) bool {
	return path == pkg+".hi" || (strings.HasPrefix(path, pkg+"/") && strings.HasSuffix(path, ".hi"))
}

// moduleOfFile is the module path a package file holds (geom/a/b.hi is
// geom::a::b).
func moduleOfFile(path string) string {
	return strings.ReplaceAll(strings.TrimSuffix(path, ".hi"), "/", "::")
}

// Resolve reads the workspace manifest and resolves its package graph.
// A fetched package pinned by pins (hi.lock's packages, by name@version)
// is read from store; with online, any other is fetched and vendored into
// store, else it is an error naming the package hibuild must fetch. A
// workspace without a manifest has no packages.
func Resolve(ctx context.Context, workspace string, store *blobstore.Store[hash.Hash], pins []Pin, online bool) (*Graph, error) {
	ps := &Graph{Selected: map[string]*Package{}}
	manifest := filepath.Join(workspace, ManifestFile)
	src, err := os.ReadFile(manifest)
	if os.IsNotExist(err) {
		return ps, nil
	}
	if err != nil {
		return nil, err
	}
	ps.stamp(manifest)
	root, err := ParseManifest(ManifestFile, src)
	if err != nil {
		return nil, err
	}
	r := &pkgResolver{
		ctx: ctx, workspace: workspace, store: store, online: online, graph: ps, root: root,
		pins: map[string]Pin{}, read: map[string]*Package{},
	}
	for _, p := range pins {
		r.pins[p.Name+"@"+p.Version] = p
	}
	type pending struct {
		req  Requirement
		from string // the requiring package, for errors
		base string // its directory, for path sources; "" if fetched
	}
	var queue []pending
	for _, req := range root.Requires {
		ps.Root = append(ps.Root, req.Name)
		queue = append(queue, pending{req, root.Name, workspace})
	}
	for len(queue) > 0 {
		q := queue[0]
		queue = queue[1:]
		p, fresh, err := r.visit(q.req, q.from, q.base)
		if err != nil {
			return nil, err
		}
		if !fresh {
			continue
		}
		for _, req := range p.manifest.Requires {
			queue = append(queue, pending{req, p.Name + " " + p.Version.String(), p.dir})
		}
	}
	// Minimal version selection: the highest version read of each name.
	byName := map[string][]*Package{}
	for _, p := range r.read {
		byName[p.Name] = append(byName[p.Name], p)
	}
	for name, versions := range byName {
		best := versions[0]
		for _, p := range versions[1:] {
			if p.Version.Compare(best.Version) > 0 {
				best = p
			}
		}
		for _, p := range versions {
			if !p.Version.compatible(best.Version) {
				return nil, fmt.Errorf("package %s is required at incompatible versions %s and %s", name, p.Version, best.Version)
			}
		}
		if name == root.Name {
			return nil, fmt.Errorf("package %s requires the workspace package %s", best.Name, name)
		}
		ps.Selected[name] = best
	}
	for _, p := range r.read {
		for _, req := range p.manifest.Requires {
			p.Requires = append(p.Requires, req.Name)
		}
		sort.Strings(p.Requires)
	}
	// Keep what the selected versions reach: a package only a superseded
	// version required is not part of the build.
	reached := map[string]bool{}
	var reach func(string)
	reach = func(name string) {
		if reached[name] {
			return
		}
		reached[name] = true
		for _, d := range ps.Selected[name].Requires {
			reach(d)
		}
	}
	for _, n := range ps.Root {
		reach(n)
	}
	for name := range ps.Selected {
		if !reached[name] {
			delete(ps.Selected, name)
		}
	}
	for _, p := range r.read {
		if reached[p.Name] {
			ps.read = append(ps.read, p)
		}
	}
	sort.Slice(ps.read, func(i, j int) bool {
		a, b := ps.read[i], ps.read[j]
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		return a.Version.Compare(b.Version) < 0
	})
	for _, name := range slices.Sorted(maps.Keys(ps.Selected)) {
		if err := ps.checkModules(ps.Selected[name]); err != nil {
			return nil, err
		}
	}
	return ps, nil
}

// pkgResolver reads package versions for Resolve.
type pkgResolver struct {
	ctx       context.Context
	workspace string
	store     *blobstore.Store[hash.Hash]
	online    bool
	graph     *Graph // receives the stamps of the files read
	root      *Manifest
	pins      map[string]Pin
	read      map[string]*Package // name@version
}

// visit reads the package version req names, once: fresh reports a
// first read.
func (r *pkgResolver) visit(req Requirement, from, base string) (*Package, bool, error) {
	key := req.Name + "@" + req.Version.String()
	source, dir, err := r.canonical(req, from, base)
	if err != nil {
		return nil, false, err
	}
	if p, ok := r.read[key]; ok {
		if p.Source != source {
			return nil, false, fmt.Errorf("package %s %s has two sources: %s and %s (required by %s)", req.Name, req.Version, p.Source, source, from)
		}
		return p, false, nil
	}
	files, err := r.load(req, source, dir)
	if err != nil {
		return nil, false, fmt.Errorf("package %s %s (required by %s): %w", req.Name, req.Version, from, err)
	}
	digest, _ := encodeTree(files)
	if pin, ok := r.pins[key]; ok && pin.Source == source && dir == "" && pin.Digest != digest {
		return nil, false, fmt.Errorf("package %s %s from %s has tree digest %s, but hi.lock pins %s: the source changed or was tampered with",
			req.Name, req.Version, source, digest, pin.Digest)
	}
	text, ok := files[ManifestFile]
	if !ok {
		return nil, false, fmt.Errorf("package %s %s from %s has no %s", req.Name, req.Version, source, ManifestFile)
	}
	m, err := ParseManifest(req.Name+"/"+ManifestFile, text)
	if err != nil {
		return nil, false, err
	}
	if m.Name != req.Name || m.Version.Compare(req.Version) != 0 {
		return nil, false, fmt.Errorf("%s requires %s %s, but %s holds package %s %s", from, req.Name, req.Version, source, m.Name, m.Version)
	}
	p := &Package{Name: req.Name, Version: req.Version, Source: source, Digest: digest, Files: files, dir: dir, manifest: m}
	r.read[key] = p
	return p, true, nil
}

// canonical is req's canonical source and, for a path source, its
// directory.
func (r *pkgResolver) canonical(req Requirement, from, base string) (string, string, error) {
	s := req.Source
	switch {
	case s.Path != "":
		if base == "" {
			return "", "", fmt.Errorf("%s requires %s by path, but only local packages may name local directories", from, req.Name)
		}
		dir := filepath.Join(base, s.Path)
		rel, err := filepath.Rel(r.workspace, dir)
		if err != nil {
			return "", "", err
		}
		return "path:" + filepath.ToSlash(rel), dir, nil
	case s.Git != "":
		return "git:" + s.Git + "@" + s.Commit, "", nil
	default:
		c := "archive:" + s.URL + "#sha256=" + s.SHA256
		if s.StripPrefix != "" {
			c += "&strip_prefix=" + filepath.ToSlash(s.StripPrefix)
		}
		return c, "", nil
	}
}

// load reads a package tree: a path package from its directory, a pinned
// one from the CAS, any other by fetching it, then vendoring it into the
// CAS.
func (r *pkgResolver) load(req Requirement, source, dir string) (map[string][]byte, error) {
	if dir != "" {
		return readTree(dir, r.graph.stamp)
	}
	if pin, ok := r.pins[req.Name+"@"+req.Version.String()]; ok && pin.Source == source {
		files, found, err := getTree(r.store, pin.Digest)
		if err != nil || found {
			return files, err
		}
	}
	if !r.online {
		return nil, fmt.Errorf("%s is not vendored in the package store %s: run hibuild in %s to fetch it and pin it in hi.lock",
			source, r.store.Dir(), r.workspace)
	}
	var files map[string][]byte
	var err error
	if req.Source.Git != "" {
		files, err = fetchGit(r.ctx, req.Source.Git, req.Source.Commit)
	} else {
		files, err = fetchArchive(r.ctx, req.Source.URL, req.Source.SHA256, req.Source.StripPrefix)
	}
	if err != nil {
		return nil, err
	}
	return files, putTree(r.store, files)
}

// checkModules checks p's modules: each file holds the module its path
// names, and imports only the standard library, p's own modules and those
// of the packages p requires.
func (ps *Graph) checkModules(p *Package) error {
	for _, path := range slices.Sorted(maps.Keys(p.Files)) {
		if !isModuleFile(p.Name, path) {
			continue
		}
		data := p.Files[path]
		f, err := hisyntax.Parse(data, hash.Bytes(data))
		if err != nil {
			return fmt.Errorf("package %s: %s: %w", p.Name, path, err)
		}
		if want := moduleOfFile(path); f.Module != want {
			return fmt.Errorf("package %s: %s declares module %s, not %s", p.Name, path, f.Module, want)
		}
		for _, imp := range imports(f) {
			if err := ps.checkImport(p.Name, p.Requires, imp); err != nil {
				return fmt.Errorf("package %s: %s: %w", p.Name, path, err)
			}
		}
	}
	return nil
}

// checkImport checks that code of package from (empty for the workspace),
// which requires requires, may import module.
func (ps *Graph) checkImport(from string, requires []string, module string) error {
	if strings.HasPrefix(module, std.Prefix) {
		return nil
	}
	owner := ps.Owner(module)
	switch {
	case owner == nil && from == "":
		return nil
	case owner == nil:
		return fmt.Errorf("import %s: no package %s requires provides it", module, from)
	case owner.Name == from || slices.Contains(requires, owner.Name):
		return nil
	case from == "":
		return fmt.Errorf("import %s: the workspace manifest does not require package %s", module, owner.Name)
	default:
		return fmt.Errorf("import %s: package %s does not require package %s", module, from, owner.Name)
	}
}

// WorkspaceImports checks the imports of workspace sources against the
// packages and returns the packages they import directly, sorted.
func (ps *Graph) WorkspaceImports(sources map[string][]byte) ([]string, error) {
	used := map[string]bool{}
	for _, path := range slices.Sorted(maps.Keys(sources)) {
		data := sources[path]
		f, err := hisyntax.Parse(data, hash.Bytes(data))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if owner := ps.Owner(f.Module); owner != nil {
			return nil, fmt.Errorf("%s: module %s belongs to package %s", path, f.Module, owner.Name)
		}
		for _, imp := range imports(f) {
			if err := ps.checkImport("", ps.Root, imp); err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
			if owner := ps.Owner(imp); owner != nil {
				used[owner.Name] = true
			}
		}
	}
	return slices.Sorted(maps.Keys(used)), nil
}

func imports(f *hisyntax.File) []string {
	var out []string
	for _, d := range f.Decls {
		if d.Kind == hisyntax.DeclImport {
			out = append(out, d.Path)
		}
	}
	return out
}

// encodeTree is a package tree's canonical encoding — the CBOR map
// {"files": {path: digest}} — and its digest, the tree digest.
func encodeTree(files map[string][]byte) (hash.Hash, []byte) {
	entries := make(map[string]any, len(files))
	for path, data := range files {
		h := hash.Bytes(data)
		entries[path] = h[:]
	}
	blob := cbor.EncodeMaps(map[string]any{"files": entries})
	return hash.Bytes(blob), blob
}

// putTree vendors a package tree into the store: each file, then the
// tree encoding addressed by the tree digest.
func putTree(c *blobstore.Store[hash.Hash], files map[string][]byte) error {
	for _, data := range files {
		if _, err := c.Put(data); err != nil {
			return err
		}
	}
	_, blob := encodeTree(files)
	_, err := c.Put(blob)
	return err
}

// getTree reads the package tree with digest from the store; false when
// the store does not hold it. Every blob is checked against its address.
func getTree(c *blobstore.Store[hash.Hash], digest hash.Hash) (map[string][]byte, bool, error) {
	ok, err := c.Has(digest)
	if err != nil || !ok {
		return nil, false, err
	}
	blob, err := c.Get(digest)
	if err != nil {
		return nil, false, err
	}
	v, err := cbor.Decode(blob)
	if err != nil {
		return nil, false, fmt.Errorf("package tree %s: %w", digest, err)
	}
	top, _ := v.(map[string]any)
	entries, ok := top["files"].(map[string]any)
	if !ok || len(top) != 1 {
		return nil, false, fmt.Errorf("package tree %s is not a tree encoding", digest)
	}
	files := make(map[string][]byte, len(entries))
	for path, e := range entries {
		raw, ok := e.([]byte)
		if !ok || len(raw) != len(hash.Hash{}) || !filepath.IsLocal(path) {
			return nil, false, fmt.Errorf("package tree %s: bad entry %q", digest, path)
		}
		if files[path], err = c.Get(hash.Hash(raw)); err != nil {
			return nil, false, fmt.Errorf("package tree %s: %s: %w", digest, path, err)
		}
	}
	return files, true, nil
}

// readTree reads a local package directory: its regular files by
// slash-separated path, leaving out hidden files and directories (.git,
// .hicache). Any other kind of file is an error. stamp is told every
// directory and file read.
func readTree(dir string, stamp func(path string)) (map[string][]byte, error) {
	files := map[string][]byte{}
	err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if path != dir && strings.HasPrefix(d.Name(), ".") {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		stamp(path)
		switch {
		case d.IsDir():
			return nil
		case !d.Type().IsRegular():
			return fmt.Errorf("%s is not a regular file", path)
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		data, err := os.ReadFile(path)
		files[filepath.ToSlash(rel)] = data
		return err
	})
	return files, err
}
