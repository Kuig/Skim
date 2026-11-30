"""Retention of results so that their cut groups can be expanded later.

Results live in memory for the life of the process (the MCP server or a GUI
session), the oldest dropped first beyond ``max_results``. A store built with
``sidecar=True`` also saves each result next to its input document as
``<name>.skim-<result_id>.json``, holding the original text and the groups,
so it survives a restart; it is found again when the document path is given
with the result id. A sidecar that cannot be written only costs a warning, and
one that cannot be read counts as an unknown result.

A store may be used by several threads at once (the MCP server runs tool
calls concurrently): every access to the results in memory holds a lock.
"""
from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from skim.errors import UnknownResultError
from skim.logger import log_save, log_warning
from skim.models import CutGroup
from skim.rendering import group_text, render
from skim.serialization import known_fields, sidecar_path

if TYPE_CHECKING:
    from skim.settings import SkimSettings

__all__ = ["StoredResult", "ResultStore", "sidecar_path_for"]

_RESULT_ID_RE = re.compile(r"^[0-9a-f]{8,64}$")


def sidecar_path_for(document: str | Path, result_id: str) -> Path:
    """Sidecar file of a result: ``<name>.skim-<result_id>.json`` next to the document."""
    return sidecar_path(document, result_id)


@dataclass
class StoredResult:
    """What ``expand`` needs: the original text and the cut groups.

    Attributes:
        result_id: Identifier of the result.
        text: The original text.
        groups: Cut groups in document order.
        source_path: Input document, if the text came from a file.
    """

    result_id: str
    text: str
    groups: list[CutGroup] = field(default_factory=list)
    source_path: str | None = None

    def group(self, group_id: int) -> CutGroup:
        """Return a group by id.

        Raises:
            UnknownResultError: No such group in this result.
        """
        for group in self.groups:
            if group.id == group_id:
                return group
        known = ", ".join(str(g.id) for g in self.groups) or "none"
        raise UnknownResultError(f"Result {self.result_id} has no cut group #{group_id} (groups: {known}).")

    @classmethod
    def load(cls, path: str | Path) -> StoredResult:
        """Load a result sidecar, ignoring keys this version does not know.

        Args:
            path: Path of the sidecar.

        Returns:
            The stored result.

        Raises:
            UnknownResultError: The file cannot be read or does not hold a result.
        """
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                raise TypeError("not a JSON object")
            known = known_fields(cls, data, str(path))
            known["groups"] = [CutGroup(**known_fields(CutGroup, g, str(path))) for g in known.get("groups", [])]
            return cls(**known)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            raise UnknownResultError(f"The saved result {path} cannot be read ({exc}); run the condensation "
                                     "again.") from exc

    def save(self, path: str | Path) -> None:
        """Write the result sidecar.

        Args:
            path: Path of the sidecar.
        """
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, ensure_ascii=False)


class ResultStore:
    """In-memory store of results, with optional sidecar files.

    Args:
        max_results: Results kept in memory; the oldest go first.
        sidecar: Also save each result next to its input document.
    """

    def __init__(self, max_results: int = 64, sidecar: bool = False) -> None:
        self.max_results = max_results
        self.sidecar = sidecar
        self._results: OrderedDict[str, StoredResult] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: SkimSettings) -> ResultStore:
        """A store with the settings' ``state`` section: its size and whether results are saved."""
        return cls(settings.state.max_results, settings.state.sidecar)

    def __len__(self) -> int:
        with self._lock:
            return len(self._results)

    def put(self, result: StoredResult) -> None:
        """Keep a result, and save its sidecar when the store saves them and a source path is known."""
        self._keep(result)
        if self.sidecar and result.source_path:
            path = sidecar_path_for(result.source_path, result.result_id)
            try:
                result.save(path)
            except OSError as exc:
                log_warning(f"Result {result.result_id} could not be saved to {path}: {exc}")
                return
            log_save(f"Result {result.result_id} saved to {path}")

    def _keep(self, result: StoredResult) -> None:
        with self._lock:
            self._results[result.result_id] = result
            self._results.move_to_end(result.result_id)
            while len(self._results) > self.max_results:
                self._results.popitem(last=False)

    def get(self, result_id: str, path: str | Path | None = None) -> StoredResult:
        """Find a result in memory, or in the sidecar next to ``path``.

        Raises:
            UnknownResultError: The id is unknown or expired, or its sidecar
                cannot be read.
        """
        with self._lock:
            stored = self._results.get(result_id)
            if stored is not None:
                self._results.move_to_end(result_id)
                return stored
        if path is not None and _RESULT_ID_RE.match(result_id):
            sidecar = sidecar_path_for(path, result_id)
            if sidecar.is_file():
                stored = StoredResult.load(sidecar)
                self._keep(stored)
                return stored
        raise UnknownResultError(
            f"Unknown or expired result id '{result_id}'. Run the condensation again to get a "
            "fresh result id (the same input and parameters give the same id), or read the "
            "original document directly."
        )

    def expand(self, result_id: str, group_ids: Iterable[int], path: str | Path | None = None) -> dict[int, str]:
        """Original text of some cut groups.

        Args:
            result_id: Result identifier.
            group_ids: Groups to expand.
            path: Input document, to look for a sidecar.

        Returns:
            Group id to original text, in the order requested.

        Raises:
            UnknownResultError: Unknown result or group.
        """
        stored = self.get(result_id, path)
        return {gid: group_text(stored.text, stored.group(gid)) for gid in group_ids}

    def render_partial(
        self, result_id: str, expanded: Iterable[int], path: str | Path | None = None, plain: bool = False,
    ) -> str:
        """The result's text with the given groups expanded and the others as markers.

        ``plain=True`` shows a plain ``[...]`` instead of each numbered marker.

        Raises:
            UnknownResultError: Unknown result or group.
        """
        stored = self.get(result_id, path)
        wanted = list(expanded)
        for gid in wanted:
            stored.group(gid)
        return render(stored.text, stored.groups, set(wanted), plain)
