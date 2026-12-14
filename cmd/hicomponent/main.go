package main

import (
	"os"

	"hilang/internal/toolkit"
)

func main() { os.Exit(toolkit.RunTool("hicomponent", os.Args[1:])) }
