package main

import (
	"os"

	"hilang/internal/toolkit"
)

func main() { os.Exit(toolkit.RunTool("hidoc", os.Args[1:])) }
