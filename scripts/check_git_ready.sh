#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
failed=false

if grep -RIlE \
  '/home/[^/[:space:]]+|/Users/[^/[:space:]]+|/ダウンロード|src/torobo_perception|block_state_analysis' \
  --exclude=check_git_ready.sh \
  --exclude-dir=.git --exclude-dir=.venv --exclude-dir=build \
  --exclude-dir=install --exclude-dir=log "$repo_root" >/dev/null; then
  echo "ERROR: machine-specific path or old package name remains." >&2
  failed=true
fi

secret_name_count="$(find "$repo_root" \
  \( -name 'ghp_*' -o -name 'github_pat_*' -o -name '.env' \) \
  -printf x | wc -c)"
if [[ "$secret_name_count" != "0" ]]; then
  echo "ERROR: a secret-like filename exists; value intentionally not printed." >&2
  failed=true
fi

large_count="$(find "$repo_root" -type f -size +95M \
  -not -path '*/.git/*' -not -path '*/.venv/*' -printf x | wc -c)"
if [[ "$large_count" != "0" ]]; then
  echo "ERROR: file larger than 95 MiB found." >&2
  failed=true
fi

model_relative="src/torobo_block_perception/models/yolo26s_blocks_seg_cpu_416.torchscript.pt"
model_path="$repo_root/$model_relative"
model_sha="93fa7ea204b5e662109805611fa882970683d6034b4108cc0ad5170c770076fc"
model_size="41596082"
if [[ ! -f "$model_path" ]]; then
  echo "ERROR: required runtime model is missing." >&2
  failed=true
else
  actual_sha="$(sha256sum "$model_path" | cut -d' ' -f1)"
  actual_size="$(stat -c '%s' "$model_path")"
  if [[ "$actual_sha" != "$model_sha" || "$actual_size" != "$model_size" ]]; then
    echo "ERROR: runtime model checksum or size does not match manifest." >&2
    failed=true
  fi
  if git -C "$repo_root" check-ignore -q "$model_relative"; then
    echo "ERROR: runtime model must be included in Git." >&2
    failed=true
  fi
fi

if [[ "$failed" == true ]]; then
  exit 1
fi
echo "Git-readiness checks passed."
