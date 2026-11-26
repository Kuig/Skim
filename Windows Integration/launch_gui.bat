@echo off
rem Start the Skim GUI from the project's virtual environment.
rem Drop a .md or .txt file on this script to open it directly.
set "ROOT=%~dp0.."
call "%ROOT%\.venv\Scripts\activate.bat"
cd /d "%ROOT%"
if "%~1"=="" (
    skim gui
) else (
    skim gui "%~1"
)
