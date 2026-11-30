# Roda lint e testes (unitários + integração).
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
& .\.venv\Scripts\Activate.ps1
ruff check .
pytest @args
