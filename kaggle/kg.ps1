# Run the Kaggle CLI with the token from the user-level environment (registry).
# The token is never printed. Usage: powershell -File kg.ps1 kernels status <ref>
$t = (Get-ItemProperty -Path HKCU:\Environment -Name KAGGLE_API_TOKEN -ErrorAction SilentlyContinue).KAGGLE_API_TOKEN
if (-not $t) { Write-Error "KAGGLE_API_TOKEN not set (user env)"; exit 1 }
$env:KAGGLE_API_TOKEN = $t
& "$PSScriptRoot\..\.venv\Scripts\kaggle.exe" @args
exit $LASTEXITCODE
