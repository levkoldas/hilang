package main

import (
	"os"

	"hilang/internal/toolkit"
)

func main() { os.Exit(toolkit.RunTool("higrad", os.Args[1:])) }
