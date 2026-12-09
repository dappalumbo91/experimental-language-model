# Downloads TinyStories-valid.txt (19,447,282 bytes) from the roneneldan/TinyStories dataset on Hugging Face.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force -Path data | Out-Null
$url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
Invoke-WebRequest -Uri $url -OutFile "data/TinyStories-valid.txt"
"saved data/TinyStories-valid.txt ({0} bytes; expected 19447282)" -f (Get-Item "data/TinyStories-valid.txt").Length
