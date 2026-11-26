@echo off
REM Launch the Skim GUI from the project's virtual environment:
REM   launch_gui.bat [document]
REM With a document (the "Open with Skim" context menu entry, or a file dropped on
REM this script), the GUI starts with it as its input. The GUI starts from the
REM project root, where config.json is found. On failure the window stays open so
REM the error can be read.
setlocal
set "INPUT=%~f1"
cd /d "%~dp0.."

if not exist ".venv\Scripts\activate.bat" (
    echo Error: virtual environment not found at .venv\Scripts\activate.bat
    echo Create it first with: python -m venv .venv
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
if "%INPUT%"=="" (
    skim gui
) else (
    skim gui "%INPUT%"
)
if errorlevel 1 pause
