param([string]$OutputDir = 'data/raw')

$ErrorActionPreference = 'Stop'
$expected = 'a920094d5e470e3705f4691c0d6dff54'
$name = 'Galaxy10_DECals_NoDuplicated.h5'
$null = New-Item -ItemType Directory -Force -Path $OutputDir
$target = Join-Path (Resolve-Path -LiteralPath $OutputDir).Path $name
if (Test-Path -LiteralPath $target) {
    if ((Get-FileHash -LiteralPath $target -Algorithm MD5).Hash.ToLowerInvariant() -ne $expected) {
        throw "Existing release has the wrong checksum at $target"
    }
    Write-Output $target
    return
}
$partial = "$target.partial"
$url = "https://zenodo.org/records/10845026/files/$name"
for ($attempt = 1; $attempt -le 3; $attempt++) {
    $curlArgs = @('--fail', '--location', '--silent', '--show-error', '--connect-timeout', '30', '--output', $partial)
    if ((Test-Path -LiteralPath $partial) -and (Get-Item -LiteralPath $partial).Length -gt 0) {
        $curlArgs += @('--continue-at', '-')
    }
    & curl.exe @curlArgs $url
    if ($LASTEXITCODE -eq 0) { break }
    if ($attempt -eq 3) {
        throw "Download failed with exit code $LASTEXITCODE. Partial file is at $partial"
    }
}
if ((Get-FileHash -LiteralPath $partial -Algorithm MD5).Hash.ToLowerInvariant() -ne $expected) {
    throw "Downloaded release has the wrong checksum at $partial"
}
Move-Item -LiteralPath $partial -Destination $target
Write-Output $target
