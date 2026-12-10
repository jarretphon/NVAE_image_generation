@echo off
REM One-click NVAE oral-exam demo (Windows). Lives in demo\ inside the repository.
REM First run creates .venv-eval in the repository root and installs packages (needs internet, ~5 min).
cd /d "%~dp0.."
if exist .venv-eval\Scripts\python.exe goto run

set "PY="
set "RELAX="
for %%v in (3.12 3.11 3.10) do if not defined PY (py -%%v -c "pass" >nul 2>&1 && set "PY=py -%%v")
if not defined PY (py -3 -c "pass" >nul 2>&1 && (set "PY=py -3" & set "RELAX=1"))
if not defined PY (python -c "pass" >nul 2>&1 && (set "PY=python" & set "RELAX=1"))
if not defined PY (
  echo No Python found. Install Python 3.12, e.g. run:  winget install Python.Python.3.12
  echo then run this file again.
  pause & exit /b 1
)
echo Using: %PY%
%PY% --version
echo Creating Python environment .venv-eval ...
%PY% -m venv .venv-eval || (echo Could not create the environment. & pause & exit /b 1)
.venv-eval\Scripts\python.exe -m pip install --upgrade pip
if defined RELAX (
  echo Python is not 3.10-3.12: installing current package versions instead of the pinned ones.
  .venv-eval\Scripts\python.exe -m pip install torch torchvision torch-fidelity==0.4.0 numpy scipy Pillow matplotlib || goto fail
) else (
  .venv-eval\Scripts\python.exe -m pip install -r evaluation\requirements.txt matplotlib || goto fail
)

:run
.venv-eval\Scripts\python.exe demo\run_demo.py %*
pause
exit /b 0

:fail
echo Package install failed. Delete the .venv-eval folder, fix the error above, and run again.
pause
exit /b 1
