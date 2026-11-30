# Instala o projeto localmente no Windows (PowerShell).
# Se der erro de política de execução: Set-ExecutionPolicy -Scope Process Bypass
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Test-Path ".venv")) {
    Write-Host ">> Criando virtualenv em .venv"
    py -3.12 -m venv .venv
}
& .\.venv\Scripts\Activate.ps1

Write-Host ">> Instalando dependências"
python -m pip install --upgrade pip --quiet
pip install -r requirements-dev.txt --quiet

Write-Host ">> Conferindo o dataset"
python scripts\download_data.py

Write-Host "`nPronto! Para subir a API:  .\scripts\run.ps1"
Write-Host "Para rodar os testes:      .\scripts\test.ps1"
