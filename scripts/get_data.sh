#!/usr/bin/env bash
# Downloads the data used by elmd_train and verifies size + SHA-256 against scripts/data_manifest.txt:
#   data/TinyStories-valid.txt  (19.4 MB, Hugging Face dataset roneneldan/TinyStories)
#   data/pg19/*.txt             (8 public-domain books from the PG-19 test split, 2.4 MB, for the long-context parts)
# Usage: scripts/get_data.sh [--no-books]
set -euo pipefail
cd "$(dirname "$0")/.."
BOOKS=1
[ "${1:-}" = "--no-books" ] && BOOKS=0
mkdir -p data/pg19
fail=0
while read -r sha size path url; do
  case "$sha" in \#*|"") continue ;; esac
  if [ "$BOOKS" = 0 ] && [[ "$path" == data/pg19/* ]]; then continue; fi
  if [ -f "$path" ] && [ "$(wc -c < "$path")" = "$size" ] && [ "$(sha256sum "$path" | cut -d' ' -f1)" = "$sha" ]; then
    echo "ok       $path"; continue
  fi
  echo "download $path"
  curl -L --fail --silent --show-error -o "$path" "$url"
  got_size=$(wc -c < "$path"); got_sha=$(sha256sum "$path" | cut -d' ' -f1)
  if [ "$got_size" != "$size" ] || [ "$got_sha" != "$sha" ]; then
    echo "MISMATCH $path: size $got_size (expected $size), sha256 $got_sha (expected $sha)" >&2
    fail=1
  fi
done < scripts/data_manifest.txt
[ "$fail" = 0 ] && echo "all files verified" || { echo "some files did not match the pinned checksums" >&2; exit 1; }
