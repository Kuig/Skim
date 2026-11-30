"""Vector arithmetic in pure Python or with numpy.

Two interchangeable backends implement the few operations Skim needs:
normalising vectors, cosine similarities, centroids, and the inner loop of the
greedy selection (marginal gains of every candidate of a block, cover update).
A coverage block has one row per client (what has to be represented) and one
column per candidate (what can be kept); without coverage pieces it is square.
``implementation: auto`` uses numpy when it is installed, ``python`` forces the
pure-Python backend, and ``numpy`` requires numpy and fails clearly without it.

The two backends compute the same quantities in a different order, so results
agree up to floating-point rounding (relative differences around 1e-12).
Wherever a comparison decides an outcome (greedy choice, segmentation
boundary), the compared value is first rounded to :data:`DECISION_DIGITS`
decimal places and ties go to the earliest unit in the text, so both backends
make the same decisions. Scores in results agree within :data:`SCORE_TOLERANCE`.

Similarities used for coverage are cosines clipped to ``[0, 1]``
(``max(0, cos)``): an anti-correlated unit represents nothing.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol

from skim.errors import BackendUnavailableError, ConfigurationError

__all__ = [
    "DECISION_DIGITS",
    "SCORE_TOLERANCE",
    "VectorBackend",
    "PythonBackend",
    "NumpyBackend",
    "get_backend",
    "numpy_available",
    "weighted_direction",
]

DECISION_DIGITS = 9
SCORE_TOLERANCE = 1e-9


class VectorBackend(Protocol):
    """Operations on a matrix of row vectors (one row per unit)."""

    name: str

    def normalize_rows(self, rows: list[list[float]]) -> Any:
        """Return the rows scaled to unit length, as the backend's matrix type."""
        ...

    def normalize(self, vector: list[float]) -> list[float]:
        """Return ``vector`` scaled to unit length."""
        ...

    def row(self, matrix: Any, index: int) -> list[float]:
        """Return one row as a list of floats."""
        ...

    def similarity_block(self, matrix: Any, ids: list[int]) -> Any:
        """Clipped cosine similarities among the rows ``ids`` (a square block)."""
        ...

    def coverage_block(
        self,
        matrix: Any,
        ids: list[int],
        pieces: Any,
        clients: list[tuple[int, int | None]],
        local_pieces: dict[int, list[int]],
    ) -> Any:
        """Clients-by-candidates similarities of a block with coverage pieces.

        Args:
            matrix: Unit vectors.
            ids: Candidate units (columns).
            pieces: Piece vectors.
            clients: One ``(candidate position, piece row or None)`` per
                client row: a piece of that candidate, or the candidate itself.
            local_pieces: Piece rows of every candidate that has pieces.

        Entry ``(c, j)`` is 1 when client ``c`` is candidate ``j`` or one of
        its pieces (0 for a unit whose vector is zero); otherwise the clipped
        cosine of the client's vector with candidate ``j``, raised to the best
        clipped cosine with ``j``'s pieces when ``j`` has any.
        """
        ...

    def block_value(self, block: Any, i: int, j: int) -> float:
        """Entry ``(i, j)`` of a similarity block."""
        ...

    def cosines(self, matrix: Any, ids: list[int], vector: list[float]) -> list[float]:
        """Raw (unclipped) cosines between rows ``ids`` and a unit vector."""
        ...

    def pair_cosine(self, matrix: Any, a: int, b: int) -> float:
        """Raw cosine between two rows."""
        ...

    def centroid(self, matrix: Any, ids: list[int]) -> list[float]:
        """Normalised mean of rows ``ids``."""
        ...

    def gains(self, block: Any, weights: list[float], cover: list[float]) -> list[float]:
        """Marginal coverage gain of every column of a block.

        ``gain[j] = sum_k weights[k] * max(0, block[k][j] - cover[k])``.
        """
        ...

    def cover_update(self, block: Any, cover: list[float], j: int) -> list[float]:
        """Return ``max(cover[k], block[k][j])`` for every ``k``."""
        ...


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def weighted_direction(
    vectors: Sequence[Sequence[float]], weights: Sequence[float], *, normalize_each: bool = False,
) -> list[float]:
    """Unit-length direction of the weighted sum of ``vectors``.

    Computed in pure Python whatever the backend, so both backends get the
    same vector. With ``normalize_each`` every vector is scaled to unit length
    before the sum (a zero vector stays zero). A zero sum gives a zero vector.

    Raises:
        ValueError: No vectors.
    """
    if not vectors:
        raise ValueError("Cannot compute the direction of no vectors.")
    dims = len(vectors[0])
    total = [0.0] * dims
    for vector, weight in zip(vectors, weights):
        scale = weight / (_norm(vector) or 1.0) if normalize_each else weight
        for k in range(dims):
            total[k] += scale * vector[k]
    norm = _norm(total) or 1.0
    return [x / norm for x in total]


class PythonBackend:
    """Pure-Python implementation over lists of floats."""

    name = "python"

    def normalize_rows(self, rows: list[list[float]]) -> list[list[float]]:
        return [self.normalize(row) for row in rows]

    def normalize(self, vector: list[float]) -> list[float]:
        norm = _norm(vector)
        if norm == 0:
            return [0.0 for _ in vector]
        return [x / norm for x in vector]

    def row(self, matrix: list[list[float]], index: int) -> list[float]:
        return list(matrix[index])

    def similarity_block(self, matrix: list[list[float]], ids: list[int]) -> list[list[float]]:
        rows = [matrix[i] for i in ids]
        size = len(rows)
        block = [[0.0] * size for _ in range(size)]
        for a in range(size):
            block[a][a] = 1.0 if any(rows[a]) else 0.0
            row_a = rows[a]
            for b in range(a + 1, size):
                value = sum(x * y for x, y in zip(row_a, rows[b]))
                value = min(1.0, max(0.0, value))
                block[a][b] = value
                block[b][a] = value
        return block

    def block_value(self, block: list[list[float]], i: int, j: int) -> float:
        return block[i][j]

    def cosines(self, matrix: list[list[float]], ids: list[int], vector: list[float]) -> list[float]:
        return [sum(x * y for x, y in zip(matrix[i], vector)) for i in ids]

    def pair_cosine(self, matrix: list[list[float]], a: int, b: int) -> float:
        return sum(x * y for x, y in zip(matrix[a], matrix[b]))

    def centroid(self, matrix: list[list[float]], ids: list[int]) -> list[float]:
        if not ids:
            raise ValueError("Cannot compute the centroid of no vectors.")
        dims = len(matrix[ids[0]])
        total = [0.0] * dims
        for i in ids:
            row = matrix[i]
            for k in range(dims):
                total[k] += row[k]
        return self.normalize([x / len(ids) for x in total])

    def coverage_block(
        self,
        matrix: list[list[float]],
        ids: list[int],
        pieces: list[list[float]],
        clients: list[tuple[int, int | None]],
        local_pieces: dict[int, list[int]],
    ) -> list[list[float]]:
        def dot(a: list[float], b: list[float]) -> float:
            return min(1.0, max(0.0, sum(x * y for x, y in zip(a, b))))

        columns = [matrix[i] for i in ids]
        block = []
        for own, piece in clients:
            vector = matrix[ids[own]] if piece is None else pieces[piece]
            row = []
            for j, column in enumerate(columns):
                if j == own:
                    row.append(1.0 if piece is not None or any(vector) else 0.0)
                    continue
                value = dot(vector, column)
                for other in local_pieces.get(j, ()):
                    value = max(value, dot(vector, pieces[other]))
                row.append(value)
            block.append(row)
        return block

    def gains(self, block: list[list[float]], weights: list[float], cover: list[float]) -> list[float]:
        columns = len(block[0]) if block else 0
        result = [0.0] * columns
        for k in range(len(block)):
            w = weights[k]
            if w == 0:
                continue
            c = cover[k]
            row = block[k]
            for j in range(columns):
                delta = row[j] - c
                if delta > 0:
                    result[j] += w * delta
        return result

    def cover_update(self, block: list[list[float]], cover: list[float], j: int) -> list[float]:
        return [max(c, block[k][j]) for k, c in enumerate(cover)]


class NumpyBackend:
    """numpy implementation; matrices are ``float64`` arrays."""

    name = "numpy"

    def __init__(self) -> None:
        self.np = _import_numpy()

    def normalize_rows(self, rows: list[list[float]]) -> Any:
        np = self.np
        matrix = np.asarray(rows, dtype=np.float64)
        if matrix.size == 0:
            return matrix.reshape(len(rows), 0)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def normalize(self, vector: list[float]) -> list[float]:
        np = self.np
        array = np.asarray(vector, dtype=np.float64)
        norm = float(np.linalg.norm(array))
        if norm == 0:
            return [0.0 for _ in vector]
        return (array / norm).tolist()

    def row(self, matrix: Any, index: int) -> list[float]:
        return matrix[index].tolist()

    def similarity_block(self, matrix: Any, ids: list[int]) -> Any:
        np = self.np
        rows = matrix[ids]
        block = np.clip(rows @ rows.T, 0.0, 1.0)
        diagonal = (np.abs(rows).sum(axis=1) > 0).astype(np.float64)
        np.fill_diagonal(block, diagonal)
        return block

    def coverage_block(
        self,
        matrix: Any,
        ids: list[int],
        pieces: Any,
        clients: list[tuple[int, int | None]],
        local_pieces: dict[int, list[int]],
    ) -> Any:
        np = self.np
        rows = np.stack([matrix[ids[own]] if piece is None else pieces[piece] for own, piece in clients])
        block = np.clip(rows @ matrix[ids].T, 0.0, 1.0)
        for j, own_pieces in local_pieces.items():
            best = np.clip(rows @ pieces[own_pieces].T, 0.0, 1.0).max(axis=1)
            block[:, j] = np.maximum(block[:, j], best)
        for c, (own, piece) in enumerate(clients):
            block[c, own] = 1.0 if piece is not None or np.abs(rows[c]).sum() > 0 else 0.0
        return block

    def block_value(self, block: Any, i: int, j: int) -> float:
        return float(block[i, j])

    def cosines(self, matrix: Any, ids: list[int], vector: list[float]) -> list[float]:
        np = self.np
        return (matrix[ids] @ np.asarray(vector, dtype=np.float64)).tolist()

    def pair_cosine(self, matrix: Any, a: int, b: int) -> float:
        return float(matrix[a] @ matrix[b])

    def centroid(self, matrix: Any, ids: list[int]) -> list[float]:
        if not ids:
            raise ValueError("Cannot compute the centroid of no vectors.")
        return self.normalize(matrix[ids].mean(axis=0).tolist())

    def gains(self, block: Any, weights: list[float], cover: list[float]) -> list[float]:
        np = self.np
        w = np.asarray(weights, dtype=np.float64)
        c = np.asarray(cover, dtype=np.float64)
        delta = np.maximum(block - c[:, None], 0.0)
        return (w @ delta).tolist()

    def cover_update(self, block: Any, cover: list[float], j: int) -> list[float]:
        np = self.np
        return np.maximum(np.asarray(cover, dtype=np.float64), block[:, j]).tolist()


def _import_numpy() -> Any:
    import numpy

    return numpy


def numpy_available() -> bool:
    """Whether numpy can be imported."""
    try:
        _import_numpy()
    except ImportError:
        return False
    return True


def get_backend(implementation: str) -> VectorBackend:
    """Return the backend for an ``implementation`` setting.

    Args:
        implementation: ``"auto"``, ``"python"`` or ``"numpy"``.

    Returns:
        The backend.

    Raises:
        BackendUnavailableError: ``"numpy"`` was requested but numpy is not
            installed.
        ConfigurationError: The value is unknown.
    """
    if implementation == "python":
        return PythonBackend()
    if implementation == "numpy":
        try:
            return NumpyBackend()
        except ImportError as exc:
            raise BackendUnavailableError(
                "implementation is 'numpy' but numpy is not installed. Install it with "
                "pip install numpy, or set implementation to 'auto' or 'python'."
            ) from exc
    if implementation == "auto":
        try:
            return NumpyBackend()
        except ImportError:
            return PythonBackend()
    raise ConfigurationError(f"implementation must be 'auto', 'python' or 'numpy', got {implementation!r}.")
