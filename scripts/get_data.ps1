# Downloads the data used by elmd_train and verifies size + SHA-256 against scripts/data_manifest.txt.
#   data\TinyStories-valid.txt (19.4 MB), data\pg19\*.txt (8 public-domain books, 2.4 MB)
# Usage: scripts\get_data.ps1 [-NoBooks]
param([switch]$NoBooks)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force -Path data\pg19 | Out-Null
$fail = $false
foreach ($line in Get-Content scripts\data_manifest.txt) {
  if ($line -match '^\s*#' -or $line.Trim() -eq '') { continue }
  $sha, $size, $path, $url = $line -split '\s+'
  if ($NoBooks -and $path -like 'data/pg19/*') { continue }
  $p = $path -replace '/', '\'
  if ((Test-Path $p) -and ((Get-Item $p).Length -eq [int64]$size) -and ((Get-FileHash $p -Algorithm SHA256).Hash.ToLower() -eq $sha)) {
    Write-Host "ok       $path"; continue
  }
  Write-Host "download $path"
  Invoke-WebRequest -Uri $url -OutFile $p
  $gotSize = (Get-Item $p).Length
  $gotSha = (Get-FileHash $p -Algorithm SHA256).Hash.ToLower()
  if ($gotSize -ne [int64]$size -or $gotSha -ne $sha) {
    Write-Error "MISMATCH $path : size $gotSize (expected $size), sha256 $gotSha (expected $sha)" -ErrorAction Continue
    $fail = $true
  }
}
if ($fail) { throw "some files did not match the pinned checksums" } else { Write-Host "all files verified" }
