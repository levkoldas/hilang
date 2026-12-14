package backend

import (
	"testing"

	"hilang/internal/query"
)

// testEngine is an in-memory query engine with the backend's queries.
func testEngine(t testing.TB) *query.Engine {
	t.Helper()
	s, err := query.NewStore("")
	if err != nil {
		t.Fatal(err)
	}
	e := query.NewEngine(s)
	RegisterQueries(e)
	return e
}
