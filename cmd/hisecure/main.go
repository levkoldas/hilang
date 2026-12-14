package main

import (
	"os"

	"hilang/internal/toolkit"
)

func main() { os.Exit(toolkit.RunTool("hisecure", os.Args[1:])) }
