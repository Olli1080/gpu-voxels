#!/bin/bash
# Runs tests/cuda_parity/cuda_rebuild_dump in parts (GVL_DUMP_PART) as parallel processes and writes the lines in the order of the golden file.
# Usage (repository root, the CUDA bin directory on PATH): tools/cuda_rebuild_dump_parallel.sh [jobs, default 8] > rebuild_lines.txt
# One process needs over an hour on one core (the GPU is 90 % idle); 8 processes: about 5 minutes on the i7-14700K / GTX 1060 (measured 2026-12-18).
exe=build/cuda-rel/tests/cuda_parity/cuda_rebuild_dump.exe
jobs=${1:-8}
dir=$(mktemp -d)
export exe dir
"$exe" parts 2>/dev/null | tr -d '\r' > "$dir/parts.txt"
run_part() {
	f=$(echo "$1" | tr ':' '_')
	GVL_DUMP_PART="$1" "$exe" 2>/dev/null | tr -d '\r' | grep -E "^(octcoll|octree) " > "$dir/$f.txt"
}
export -f run_part
xargs -P "$jobs" -I{} bash -c 'run_part {}' < "$dir/parts.txt"
while read -r p; do cat "$dir/$(echo "$p" | tr ':' '_').txt"; done < "$dir/parts.txt"
rm -rf "$dir"
