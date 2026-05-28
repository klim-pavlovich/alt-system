param(
    [string]$LyricWhizRepo = "https://github.com/zhuole1025/LyricWhiz.git",
    [string]$LyricWhizDir = "LyricWhiz"
)

Write-Host "Bootstrapping external data sources..."

if (Test-Path $LyricWhizDir) {
    Write-Host "Directory '$LyricWhizDir' already exists, skip clone."
} else {
    git clone $LyricWhizRepo $LyricWhizDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to clone LyricWhiz repository."
    }
}

Write-Host "Done."
