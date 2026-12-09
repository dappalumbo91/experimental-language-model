#!/usr/bin/env bash
# Downloads TinyStories-valid.txt (19,447,282 bytes) from the roneneldan/TinyStories dataset on Hugging Face.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
URL="https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
curl -L --fail -o data/TinyStories-valid.txt "$URL"
echo "saved data/TinyStories-valid.txt ($(wc -c < data/TinyStories-valid.txt) bytes; expected 19447282)"
