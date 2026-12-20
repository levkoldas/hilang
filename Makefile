.PHONY: all build vet generate-check test test-cross test-matrix test-ab test-perf test-domains repro verify-manifests conformance release ci clean

BIN_DIR ?= dist/bin
RELEASE_DIR ?= dist/release

all: build

build:
	mkdir -p $(BIN_DIR)
	CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags="-s -w -buildid=" -o $(BIN_DIR)/ ./cmd/...

vet:
	go vet ./...

generate-check:
	go generate ./internal/passes
	git diff --exit-code internal/passes/passes.json docs/reference/pass-classification.md

test:
	go test -p 4 -parallel 4 -timeout 180m ./...

test-cross: build
	$(BIN_DIR)/hitest --suite testdata --cross all --mode cross

test-matrix:
	go test -v ./internal/verify -run 'TestBPF|TestFreestanding|TestDifferentialExecutionMatrix'

test-ab: build
	$(BIN_DIR)/hitest --suite benchmarks --mode ab

test-perf: build
	$(BIN_DIR)/hitest --suite benchmarks --mode perf

test-domains: build
	$(BIN_DIR)/hitest --suite testdata/fact.hi --mode unit --domains

repro: build
	$(BIN_DIR)/hitest --suite testdata --mode repro
	go test ./internal/verify -run TestReproMatrixAllActiveTargets

verify-manifests: build
	@set -eu; \
	out="$$(mktemp -d)"; trap 'rm -rf "$$out"' EXIT; \
	solver=kernel; \
	if command -v z3 >/dev/null 2>&1 && command -v cvc5 >/dev/null 2>&1; then solver=both; fi; \
	for src in testdata/answer.hi testdata/fact.hi testdata/operators.hi testdata/floats.hi; do \
		name=$$(basename "$$src" .hi); \
		$(BIN_DIR)/hic --strict --solver "$$solver" --emit elf --target x86_64-unknown-linux-gnu -o "$$out/$$name.elf" "$$src"; \
		$(BIN_DIR)/himanifest verify --strict "$$out/$$name.elf"; \
		$(BIN_DIR)/hic --strict --solver "$$solver" --emit elf --target x86_64-unknown-none-elf --target-cpu x86-64 -o "$$out/$$name.free.elf" "$$src"; \
		$(BIN_DIR)/himanifest verify --strict "$$out/$$name.free.elf"; \
		$(BIN_DIR)/hic --strict --solver "$$solver" --emit elf --target wasm32-wasi -o "$$out/$$name.wasm32" "$$src"; \
		$(BIN_DIR)/himanifest verify --strict "$$out/$$name.wasm32"; \
		$(BIN_DIR)/hic --strict --solver "$$solver" --emit elf --target wasm64-wasi -o "$$out/$$name.wasm64" "$$src"; \
		$(BIN_DIR)/himanifest verify --strict "$$out/$$name.wasm64"; \
	done; \
	$(BIN_DIR)/hic --solver "$$solver" --emit elf --target x86_64-unknown-linux-gnu -o "$$out/reduce.elf" testdata/reduce.hi; \
	$(BIN_DIR)/himanifest verify "$$out/reduce.elf"; \
	$(BIN_DIR)/hic --strict --solver "$$solver" --emit elf --target bpfel-unknown-none -o "$$out/operators.bpf.o" testdata/operators.hi; \
	$(BIN_DIR)/himanifest verify --strict "$$out/operators.bpf.o"; \
	$(BIN_DIR)/hic --backend llvm --emit elf --target x86_64-unknown-linux-gnu -o "$$out/fact.llvm.elf" testdata/fact.hi; \
	$(BIN_DIR)/himanifest verify "$$out/fact.llvm.elf"

conformance: build
	$(BIN_DIR)/hitest --suite testdata --mode conformance

release:
	./scripts/release.sh $(RELEASE_DIR)

ci: vet generate-check test build verify-manifests test-cross test-domains repro test-ab test-perf conformance release

clean:
	go clean ./...
	rm -rf dist
