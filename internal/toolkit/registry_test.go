package toolkit

import (
	"os"
	"testing"
)

func TestEveryCommandBinaryHasImplementation(t *testing.T) {
	entries, err := os.ReadDir("../../cmd")
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		count++
		cmd, ok := Lookup(entry.Name())
		if !ok {
			t.Fatalf("%s has no registered command implementation", entry.Name())
		}
		if cmd.Run == nil || cmd.Summary == "" || len(cmd.Options) == 0 {
			t.Fatalf("%s has an incomplete command implementation", entry.Name())
		}
	}
	if count != 55 {
		t.Fatalf("expected 55 tool binaries, found %d", count)
	}
	if len(CommandNames()) != count {
		t.Fatalf("registry has %d commands, expected %d", len(CommandNames()), count)
	}
}
