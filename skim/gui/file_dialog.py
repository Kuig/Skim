"""Native file picker run in a short-lived child process.

Tk must never run inside the Streamlit process: Streamlit reruns the script
on different threads, and a Tk interpreter touched from another thread fails
intermittently. The child opens the dialog, prints the chosen path and exits.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

__all__ = ["pick_document"]

_DIALOG_SCRIPT = """
import sys
import tkinter
from tkinter import filedialog

root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
path = filedialog.askopenfilename(
    title="Choose a document",
    filetypes=[("Markdown or text", "*.md *.markdown *.txt"), ("All files", "*.*")],
)
root.destroy()
sys.stdout.write(path or "")
"""


def pick_document() -> str | None:
    """Ask the user for a document.

    Returns:
        The chosen path (relative to the current directory when inside it),
        or ``None`` when the dialog was cancelled or could not open.
    """
    try:
        completed = subprocess.run([sys.executable, "-c", _DIALOG_SCRIPT], capture_output=True, text=True)
    except OSError:
        return None
    chosen = completed.stdout.strip()
    if not chosen:
        return None
    path = Path(chosen)
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)
