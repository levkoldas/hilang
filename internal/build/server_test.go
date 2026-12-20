package build

import (
	"context"
	"net"
	"os"
	"strings"
	"testing"

	repb "github.com/bazelbuild/remote-apis/build/bazel/remote/execution/v2"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
)

// serveREAPI starts a server (no sandbox) and a client connected to it.
func serveREAPI(t *testing.T) *Remote {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	srv, err := NewServer("test", t.TempDir(), self, "none")
	if err != nil {
		t.Fatal(err)
	}
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	g := grpc.NewServer()
	srv.Register(g)
	go g.Serve(lis)
	t.Cleanup(g.Stop)
	r, err := DialRemote("grpc://" + lis.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	return r
}

// executeCommand uploads an action and executes it.
func executeCommand(t *testing.T, r *Remote, cmd *repb.Command, inputs map[string][]byte, symlinks map[string]string) (*repb.Digest, *repb.ActionResult, error) {
	t.Helper()
	ctx := context.Background()
	blobs := wireBlobs{}
	root, err := inputTree(inputs, nil, symlinks, blobs)
	if err != nil {
		t.Fatal(err)
	}
	cd, err := blobs.addProto(cmd)
	if err != nil {
		t.Fatal(err)
	}
	ad, err := blobs.addProto(&repb.Action{CommandDigest: cd, InputRootDigest: root})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.Upload(ctx, blobs); err != nil {
		t.Fatal(err)
	}
	op, err := r.execute(ctx, &repb.ExecuteRequest{ActionDigest: ad, DigestFunction: DigestFunction})
	if err != nil {
		t.Fatal(err)
	}
	if e := op.GetError(); e != nil {
		return ad, nil, status.ErrorProto(e)
	}
	var resp repb.ExecuteResponse
	if err := op.GetResponse().UnmarshalTo(&resp); err != nil {
		t.Fatal(err)
	}
	return ad, resp.Result, nil
}

func fetchOne(t *testing.T, r *Remote, d *repb.Digest) []byte {
	t.Helper()
	h, err := parseWire(d)
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.Fetch(context.Background(), map[wireHash]int64{h: d.SizeBytes})
	if err != nil {
		t.Fatal(err)
	}
	return got[h]
}

// The server speaks SHA-256 REAPI: it runs a command in its working
// directory over an input root with a symlink, and returns a declared
// file, a declared symlink and a declared directory — as a topologically
// sorted Tree whose root Directory is stored too — leaving out a declared
// path the command did not create. The result is cached.
func TestServerOutputDirectoriesWorkingDirectoryAndSymlinks(t *testing.T) {
	r := serveREAPI(t)
	ctx := context.Background()
	if err := r.CheckCapabilities(ctx, true); err != nil {
		t.Fatal(err)
	}
	script := strings.Join([]string{
		"mkdir -p out/sub",
		"cat ../src/link > out/sub/copy.txt",
		"printf '#!/bin/sh\\n' > out/run.sh",
		"chmod +x out/run.sh",
		"ln -s sub/copy.txt out/alias",
		"pwd > single.txt",
		"ln -s single.txt lone",
	}, " && ")
	cmd := &repb.Command{
		Arguments:            []string{"sh", "-c", script},
		EnvironmentVariables: []*repb.Command_EnvironmentVariable{{Name: "PATH", Value: "/usr/bin:/bin"}},
		WorkingDirectory:     "work",
		OutputPaths:          []string{"lone", "missing", "out", "single.txt"},
	}
	inputs := map[string][]byte{"src/data.txt": []byte("payload"), "work/.keep": nil}
	action, res, err := executeCommand(t, r, cmd, inputs, map[string]string{"src/link": "data.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if res.ExitCode != 0 {
		t.Fatalf("exit %d: %s", res.ExitCode, fetchOne(t, r, res.StderrDigest))
	}
	if len(res.OutputFiles) != 1 || res.OutputFiles[0].Path != "single.txt" ||
		!strings.HasSuffix(strings.TrimSpace(string(fetchOne(t, r, res.OutputFiles[0].Digest))), "/work") {
		t.Fatalf("output files %v", res.OutputFiles)
	}
	if len(res.OutputSymlinks) != 1 || res.OutputSymlinks[0].Path != "lone" || res.OutputSymlinks[0].Target != "single.txt" {
		t.Fatalf("output symlinks %v", res.OutputSymlinks)
	}
	if len(res.OutputDirectories) != 1 {
		t.Fatalf("output directories %v", res.OutputDirectories)
	}
	od := res.OutputDirectories[0]
	var tree repb.Tree
	if err := proto.Unmarshal(fetchOne(t, r, od.TreeDigest), &tree); err != nil {
		t.Fatal(err)
	}
	if !od.IsTopologicallySorted || od.Path != "out" {
		t.Fatalf("output directory %v", od)
	}
	var stored repb.Directory
	if err := proto.Unmarshal(fetchOne(t, r, od.RootDirectoryDigest), &stored); err != nil || !proto.Equal(&stored, tree.Root) {
		t.Fatalf("root directory digest does not name the tree's root: %v", err)
	}
	root := tree.Root
	if len(root.Files) != 1 || root.Files[0].Name != "run.sh" || !root.Files[0].IsExecutable {
		t.Fatalf("tree root files %v", root.Files)
	}
	if len(root.Symlinks) != 1 || root.Symlinks[0].Name != "alias" || root.Symlinks[0].Target != "sub/copy.txt" {
		t.Fatalf("tree root symlinks %v", root.Symlinks)
	}
	if len(root.Directories) != 1 || root.Directories[0].Name != "sub" || len(tree.Children) != 1 {
		t.Fatalf("tree root directories %v, %d children", root.Directories, len(tree.Children))
	}
	sub := tree.Children[0]
	if len(sub.Files) != 1 || sub.Files[0].Name != "copy.txt" || string(fetchOne(t, r, sub.Files[0].Digest)) != "payload" {
		t.Fatalf("tree child %v", sub)
	}
	cached, err := r.ac.GetActionResult(ctx, &repb.GetActionResultRequest{ActionDigest: action, DigestFunction: DigestFunction})
	if err != nil || !proto.Equal(cached.OutputDirectories[0], od) {
		t.Fatalf("cached result: %v", err)
	}
}

// Input symlinks that are absolute or leave the input root are refused.
func TestServerRefusesEscapingInputSymlinks(t *testing.T) {
	r := serveREAPI(t)
	cmd := &repb.Command{Arguments: []string{"true"}}
	for _, target := range []string{"/etc/passwd", "../../etc/passwd"} {
		_, _, err := executeCommand(t, r, cmd, map[string][]byte{"a/b": nil}, map[string]string{"a/link": target})
		if status.Code(err) != codes.InvalidArgument {
			t.Errorf("symlink to %s: %v", target, err)
		}
	}
}
