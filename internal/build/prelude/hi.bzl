# @std//rules:hi.bzl — the HILANG build rules. Each rule declares one target;
# hibuild lowers it to actions run by a persistent `hic --worker`.

def hi_library(name, srcs, deps = [], solver = "both", budgets = {}):
    """Sources checked together; a library's outputs are its checked interface."""
    _hi_rule("hi_library", name = name, srcs = srcs, deps = deps, solver = solver, budgets = budgets)

def hi_binary(name, srcs = [], deps = [], target = "", cpu = "", opt = 4, solver = "both", link = []):
    """An executable: the one source no other source imports is the program.
    link names C objects and archives (.a) defining its foreign functions."""
    _hi_rule("hi_binary", name = name, srcs = srcs, deps = deps, target = target, cpu = cpu, opt = opt, solver = solver, link = link)

def hi_test(name, srcs = [], deps = [], target = "", cpu = "", opt = 4, solver = "both", link = []):
    """A binary that is built, then run in the sandbox; it passes when it exits 0."""
    _hi_rule("hi_test", name = name, srcs = srcs, deps = deps, target = target, cpu = cpu, opt = opt, solver = solver, link = link)
