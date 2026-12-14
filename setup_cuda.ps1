$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonCommand = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($pythonCommand) {
    & $pythonCommand.Source -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'
}
if ($pythonCommand -and $LASTEXITCODE -eq 0) {
    & $pythonCommand.Source -m venv .venv
} else {
    py -3.11 -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 is required.' }
& '.venv/Scripts/python.exe' -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed.' }
& '.venv/Scripts/python.exe' -m pip install -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& '.venv/Scripts/python.exe' -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
if ($LASTEXITCODE -ne 0) { throw 'CUDA verification failed.' }
& '.venv/Scripts/python.exe' run.py check --code-only
if ($LASTEXITCODE -ne 0) { throw 'Package verification failed.' }
