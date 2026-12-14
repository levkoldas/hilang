package toolkit

import "testing"

// himon, hirt, hirate, hideploy, hiagent and hiagentsec read the typed
// testdata the §19.7, §27.3, §29.3, §38.3 and §46.2 passes read, and
// report each negative at its source line.
func TestSpecificationDomainTools(t *testing.T) {
	for _, tc := range []struct {
		check  func(domainInput) (domainReport, int)
		file   string
		metric string
		want   int
		reject string
	}{
		{checkMon, "runtime.hi", "shields", 2, "reject/ltl_unmonitorable.hi"},
		{checkRT, "avionics.hi", "schedulable", 1, "reject/rt_overload.hi"},
		{checkRT, "rt_edfvd.hi", "schedulable", 1, "reject/rt_rely.hi"},
		{checkRate, "avionics.hi", "channels", 2, "reject/rt_capacity.hi"},
		{checkDeploy, "institution.hi", "standbys", 1, "reject/edge_disconnected.hi"},
		{checkAgent, "agent.hi", "mediated", 1, "reject/agent_cap.hi"},
		{checkAgent, "assistant.hi", "outputs", 1, "reject/bdi_shield.hi"},
		{checkAgentSec, "agent.hi", "sensitiveCalls", 3, "reject/agent_injection.hi"},
	} {
		r, code := tc.check(domainInput{Sources: []Source{testdataSource(t, tc.file)}})
		if code != 0 || r.Metrics[tc.metric] != tc.want {
			t.Fatalf("%s: exit %d, %s = %d (want %d), findings %v", tc.file, code, tc.metric, r.Metrics[tc.metric], tc.want, r.Findings)
		}
		bad, _ := tc.check(domainInput{Sources: []Source{testdataSource(t, tc.reject)}})
		if len(bad.Findings) == 0 || bad.Findings[0].Span.Line == 0 {
			t.Fatalf("%s: findings %v", tc.reject, bad.Findings)
		}
	}
}
