//go:build !(linux && (amd64 || arm64))

package dap

// nativeLaunch is nil: native debugging is implemented for x86-64 and
// AArch64 Linux hosts, so every program runs under the reference
// interpreter here.
var nativeLaunch func(nativeConfig) (session, int, error)
