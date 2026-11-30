"""Reading JSON into dataclasses tolerantly, and the names of Skim's sidecar files.

Every file Skim reads back (settings, the embedding cache, result sidecars)
ignores keys it does not know, with a warning, so a file written by another
version still loads.
"""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

from skim.logger import log_warning

__all__ = ["known_fields", "sidecar_path"]


def known_fields(cls: type, data: dict[str, Any], where: str) -> dict[str, Any]:
    """The entries of ``data`` that are fields of dataclass ``cls``; the others are dropped with a warning.

    Args:
        cls: The dataclass to build.
        data: The decoded JSON object.
        where: Name of the file or section, used in the warning.

    Returns:
        The known entries, in their original order.
    """
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        log_warning(f"Ignoring unknown keys in {where}: {', '.join(unknown)}")
    return {key: value for key, value in data.items() if key in names}


def sidecar_path(document: str | Path, tag: str) -> Path:
    """A file saved next to a document: ``<name>.skim-<tag>.json``."""
    path = Path(document)
    return path.with_name(f"{path.name}.skim-{tag}.json")
