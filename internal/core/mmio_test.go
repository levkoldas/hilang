package core

import (
	"strings"
	"testing"

	"hilang/internal/hash"
)

// mmioUART is a 16550-style UART driver: the transmit register at the
// device's base and the line status register at base + 5, each a byte.
const mmioUART = `module t::uart where
  fn ready (u : cap<MMIO(0x10000000, 8), R|W>) : Int ! {mmio}
    = mmio_read8 u 0x10000005

  fn put (u : cap<MMIO(0x10000000, 8), R|W>) (c : Int) : () ! {mmio}
    = let s = ready u in mmio_write8 u 0x10000000 c

  fn putAt (base : Int) (u : cap<MMIO(base, 8), W>) (i : Int) (c : Int) : () ! {mmio}
    requires 0 ≤ i ∧ i < 8
    = mmio_write8 u (base + i) c

  fn word (u : cap<MMIO(0x10000000, 8), R|W>) : Int ! {mmio}
    = let w = mmio_write32 u 0x10000004 7 in
      let b = mmio_barrier u in
      mmio_read32 u 0x10000004

  fn main (u : cap<MMIO(0x10000000, 8), R|W>) : Int ! {mmio}
    = let a = put u 72 in let b = putAt 0x10000000 u 1 105 in word u
`

// Device accesses through a live capability, in its range and aligned,
// check; the capability is erased from parameters and accesses alike.
func TestMMIOAccessChecksAndStrips(t *testing.T) {
	md, err := elaborateText(t, mmioUART)
	if err != nil {
		t.Fatal(err)
	}
	out := EraseCapabilities(md)
	for _, d := range out.Decls {
		for _, p := range d.Params {
			if p.Type != nil && p.Type.Kind == KCap {
				t.Errorf("%s keeps capability parameter %s", d.Name, p.Name)
			}
		}
		visitTerms(d.Body, func(x *Term) bool {
			if x.Kind == KApp && len(x.Args) > 0 && x.Args[0].Kind == KVar {
				if _, ok := MMIOBuiltin(x.Args[0].Name); ok {
					for _, a := range x.Args[1:] {
						if a.Kind == KVar && a.Name == "u" {
							t.Errorf("%s: %s still passes the capability %s", d.Name, x.Args[0].Name, a.Name)
						}
					}
				}
			}
			return true
		})
	}
}

// Each access outside its capability's authority is rejected: beyond the
// range, misaligned, without the right, or without a live capability.
func TestMMIORejects(t *testing.T) {
	for name, c := range map[string]struct{ src, want string }{
		"past the range": {`module t::r where
  fn f (u : cap<MMIO(0x1000, 8), W>) : () ! {mmio} = mmio_write8 u 0x1008 1`, "not discharged"},
		"straddling the end": {`module t::r where
  fn f (u : cap<MMIO(0x1000, 8), W>) : () ! {mmio} = mmio_write64 u 0x1004 1`, "not discharged"},
		"below the base": {`module t::r where
  fn f (u : cap<MMIO(0x1000, 8), R>) : Int ! {mmio} = mmio_read8 u 0xfff`, "not discharged"},
		"misaligned": {`module t::r where
  fn f (u : cap<MMIO(0x1000, 8), W>) : () ! {mmio} = mmio_write32 u 0x1002 1`, "not discharged"},
		"unbounded index": {`module t::r where
  fn f (u : cap<MMIO(0x1000, 8), W>) (i : Int) : () ! {mmio} = mmio_write8 u (0x1000 + i) 1`, "not discharged"},
		"read-only write": {`module t::r where
  fn f (u : cap<MMIO(0x1000, 8), R>) : () ! {mmio} = mmio_write8 u 0x1000 1`, "lacks the right W"},
		"write-only read": {`module t::r where
  fn f (u : cap<MMIO(0x1000, 8), W>) : Int ! {mmio} = mmio_read8 u 0x1000`, "lacks the right R"},
		"another resource": {`module t::r where
  fn f (u : cap<Dev, W>) : () ! {mmio} = mmio_write8 u 0x1000 1`, "needs a cap<MMIO(base, len)>"},
		"revoked": {`module t::r where
  fn f (1 u : cap<MMIO(0x1000, 8), W, iso>) : () ! {mmio} = let g = revoke(u) in mmio_write8 u 0x1000 1`, "u"},
		"not a capability": {`module t::r where
  fn f (u : Int) : () ! {mmio} = mmio_write8 u 0x1000 1`, "not a live capability"},
	} {
		t.Run(name, func(t *testing.T) {
			m, err := Elaborate([]byte(c.src), hash.Bytes([]byte(c.src)))
			if err == nil {
				err = Check(m)
			}
			if err == nil {
				t.Fatalf("accepted")
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Fatalf("error %q does not mention %q", err, c.want)
			}
		})
	}
}
