package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/driver"
	"hilang/internal/domains/secure"
)

// secureCheck runs a check on the module's components and boundaries.
func secureCheck(fn func(*secure.Program) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		g, ok, err := secure.Extract(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		r, err := fn(g)
		return domainOutcome{artifact: r}, true, err
	}
}

func driverDecl(d driver.Device) string { return d.Decl }

// The secure-compilation passes (§22.6) read std::secure components,
// contexts and boundaries; the driver passes the std::driver Driver
// operations.
var secureDomain = domainTable{
	location: "internal/domains/secure",
	subject:  "@[component] function, std::secure Boundary or std::driver Driver operation for this pass",
	passes: map[string]domainPass{
		"secure-compile-verify": {class: Check, run: secureCheck(func(g *secure.Program) (map[string]any, error) { return g.VerifyCompiler() })},
		"contextual-eq-check":   {class: Check, run: secureCheck(func(g *secure.Program) (map[string]any, error) { return g.CheckClaims() })},
		"capability-boundary-check": {class: Check, run: secureCheck(func(g *secure.Program) (map[string]any, error) {
			return g.CheckCapabilities()
		})},
		"device-protocol-check": {class: Check, run: scoped([]string{"Driver"}, eachOf(driver.Extract, driverDecl, func(_ *domains.View, d driver.Device) (any, error) {
			return d.Run()
		}))},
		"driver-verify": {class: Check, run: scoped([]string{"Driver"}, eachOf(driver.Extract, driverDecl, func(_ *domains.View, d driver.Device) (any, error) {
			return d.Verify()
		}))},
	},
}
