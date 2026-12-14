// Package api is the stable Go API for embedding HILANG in agent tooling.
package api

import (
	"hilang/internal/codegen"
	"hilang/internal/compiler"
)

// Options configures one compilation.
type Options = compiler.Options

// Report summarizes one compilation.
type Report = compiler.Report

// Compile compiles HILANG source to an artifact.
func Compile(src []byte, opt Options) ([]byte, Report, error) {
	return compiler.Compile(src, opt)
}

// SupportedTargets returns all target triples accepted by the compiler.
func SupportedTargets() []string { return codegen.Supported() }

// Version is the embedded compiler version string.
func Version() string { return compiler.Version }
