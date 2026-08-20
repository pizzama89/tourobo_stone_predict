#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
expected_name="yolo26s_blocks_seg_cpu_416.torchscript.pt"
expected_sha="93fa7ea204b5e662109805611fa882970683d6034b4108cc0ad5170c770076fc"
expected_size="41596082"

if [[ $# -ne 1 ]]; then
  echo "usage: $0 /path/to/$expected_name" >&2
  exit 2
fi
source_model="$1"
if [[ ! -f "$source_model" ]]; then
  echo "model file not found: $source_model" >&2
  exit 1
fi

actual_size="$(stat -c '%s' "$source_model")"
actual_sha="$(sha256sum "$source_model" | cut -d' ' -f1)"
if [[ "$actual_size" != "$expected_size" || "$actual_sha" != "$expected_sha" ]]; then
  echo "model validation failed" >&2
  echo "expected size=$expected_size sha256=$expected_sha" >&2
  echo "actual   size=$actual_size sha256=$actual_sha" >&2
  exit 1
fi

destination="$repo_root/src/torobo_block_perception/models/$expected_name"
install -m 0644 "$source_model" "$destination"
echo "Installed validated model: $destination"
echo "The validated runtime weight is tracked by Git. Rebuild before launching."
