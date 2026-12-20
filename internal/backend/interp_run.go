package backend

import "errors"

// Interpretation is the outcome of running a module's entry under the
// reference interpreter.
type Interpretation struct {
	// Exit is the program's exit status (the entry's result); zero when
	// it trapped.
	Exit uint64
	// Trapped reports a run that stopped at a trap (hi_trap).
	Trapped bool
	// Stdout is every byte the program wrote to file descriptor 1.
	Stdout []byte
	// Steps is the number of IR blocks the run executed: its dynamic
	// cost in the interpreter's unit.
	Steps int
	// Spawned is the number of tasks the run spawned. With threads,
	// Stdout is the writes of one schedule (interp_threads.go); a native
	// run may interleave them otherwise.
	Spawned int
}

// ErrFuel reports a run that exceeded its step budget.
var ErrFuel = errFuel

// Interpret runs m's entry under the reference interpreter for at most
// fuel steps, its system calls acting on the host's files like the
// program's native code; args are the values of the command-line
// arguments, which the program sees in decimal (OpArgv).
// onCall, when non-nil, observes every function call (backend function
// name, call depth with the entry at 0, and argument words) before the
// callee's body runs, and may replace argument words in args, which the
// callee then reads (a debugger assigning a parameter); an error it
// returns aborts the run and is returned.
func Interpret(m *Module, args []uint64, fuel int, onCall func(fn string, depth int, args []uint64) error) (Interpretation, error) {
	var res Interpretation
	in := newInterpreter(m, args)
	in.fuel, in.onCall, in.stdout, in.host = fuel, onCall, &res.Stdout, &hostFiles{}
	defer in.host.closeAll()
	exit, err := in.run()
	res.Steps, res.Spawned = fuel-max(in.fuel, 0), in.spawned
	switch {
	case err == nil:
		res.Exit = exit
	case errors.Is(err, errTrap):
		res.Trapped = true
	default:
		return res, err
	}
	return res, nil
}
