package main

import (
	"os"

	"hilang/internal/toolkit"
)

func main() { os.Exit(toolkit.RunTool("hirate", os.Args[1:])) }
