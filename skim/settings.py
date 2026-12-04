"""Settings of Skim, loaded from ``config.json``.

The file is optional: every field has a default. Keys are snake_case and
mirror the dataclasses below. Loading is tolerant: unknown keys are dropped
with a warning, missing keys take their default. Values are then validated and
an invalid one raises :class:`~skim.errors.ConfigurationError`.

Dictionaries of named entries (``embedding.models``, ``languages``,
``selection.atomic_policies``) are merged over the built-in entries, so a file
that configures one model keeps the others; an entry whose name matches a
built-in one is merged field by field over it. ``selection.budget`` is the
exception: it is replaced as a whole, because its modes are mutually exclusive.
"""
from __future__ import annotations

import json
import typing
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

from skim.errors import ConfigurationError, ParameterError
from skim.logger import log_save
from skim.models import DEFAULT_LENGTH, LENGTHS, BudgetSpec, SelectionParams
from skim.serialization import known_fields

__all__ = [
    "CONFIG_FILENAME",
    "IMPLEMENTATIONS",
    "OVERSIZE_POLICIES",
    "QUERY_LENGTH_RATIOS",
    "TYPICAL_LENGTH_SHARES",
    "DEFAULT_LENGTH_TARGETS",
    "ModelProfile",
    "EmbeddingSettings",
    "SegmentationSettings",
    "LanguageProfile",
    "StateSettings",
    "SkimSettings",
    "resolve_config_path",
    "describe_length_presets",
]

CONFIG_FILENAME = "config.json"
IMPLEMENTATIONS: tuple[str, ...] = ("auto", "python", "numpy")
OVERSIZE_POLICIES: tuple[str, ...] = ("split", "error")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_UNKNOWN_MODEL_CONTEXT = 2048

QUERY_LENGTH_RATIOS: dict[str, float] = {"short": 0.2, "medium": 0.3, "long": 0.4}
"""Ceiling of each length preset for a call with a query, as a fraction of the original.

The same for every model: with a query the coverage saturates quickly, so the
presets are lengths rather than coverage targets.
"""

TYPICAL_LENGTH_SHARES: dict[str, float] = {"short": 0.4, "medium": 0.55, "long": 0.7}
"""Share of a typical document each length preset keeps without a query.

What a profile's ``length_targets`` are calibrated for; a given document
comes out shorter or longer, since the preset is a coverage target.
"""


def describe_length_presets() -> str:
    """One-line meaning of the length presets, for help texts."""
    def shares(values: dict[str, float]) -> str:
        return "/".join(f"{round(values[name] * 100)}" for name in LENGTHS)

    return (f"short/medium/long keep about {shares(TYPICAL_LENGTH_SHARES)}% of a typical document without a "
            f"query, {shares(QUERY_LENGTH_RATIOS)}% of it with one")


@dataclass
class ModelProfile:
    """Per-model embedding settings.

    Attributes:
        document_prefix: Text prepended to every unit before embedding.
        query_prefix: Text prepended to the query before embedding.
        context_tokens: Context window of the model, in tokens. Sent to Ollama
            as ``num_ctx`` and used to keep over-long units out of batches.
        length_targets: Coverage target (``min_coverage``) of each length
            preset for a call without a query, calibrated so that ``short``,
            ``medium`` and ``long`` keep about the shares of a typical
            document in :data:`TYPICAL_LENGTH_SHARES`. ``None`` uses
            :data:`DEFAULT_LENGTH_TARGETS`.
    """

    document_prefix: str = ""
    query_prefix: str = ""
    context_tokens: int = _UNKNOWN_MODEL_CONTEXT
    length_targets: dict[str, float] | None = None


_GEMMA_DOCUMENT_PREFIX = "title: none | text: "
_GEMMA_QUERY_PREFIX = "task: search result | query: "


def _targets(short: float, medium: float, long: float) -> dict[str, float]:
    return {"short": short, "medium": medium, "long": long}


def _default_model_profiles() -> dict[str, ModelProfile]:
    return {
        "bge-m3": ModelProfile(
            context_tokens=8192,
            length_targets=_targets(0.815, 0.87, 0.925),
        ),
        # EmbeddingGemma v1 (embeddinggemma:latest, :300m)
        "embeddinggemma": ModelProfile(
            document_prefix=_GEMMA_DOCUMENT_PREFIX,
            query_prefix=_GEMMA_QUERY_PREFIX,
            context_tokens=2048,
            length_targets=_targets(0.775, 0.84, 0.91),
        ),
        # EmbeddingGemma 2: every size shares the text backbone, so one profile serves them all
        "embeddinggemma-2": ModelProfile(
            document_prefix=_GEMMA_DOCUMENT_PREFIX,
            query_prefix=_GEMMA_QUERY_PREFIX,
            context_tokens=2048,
            length_targets=_targets(0.89, 0.93, 0.955),
        ),
    }


def _mean_length_targets() -> dict[str, float]:
    """Mean of the built-in profiles' targets, rounded to 0.005."""
    profiles = [p.length_targets for p in _default_model_profiles().values() if p.length_targets]
    return {name: round(sum(t[name] for t in profiles) / len(profiles) / 0.005) * 0.005 for name in LENGTHS}


DEFAULT_LENGTH_TARGETS: dict[str, float] = {name: round(value, 3) for name, value in _mean_length_targets().items()}
"""Length targets of a model without calibrated ones: the mean of the built-in profiles."""


@dataclass
class EmbeddingSettings:
    """How embeddings are obtained.

    Attributes:
        provider: UnifiedAiClient provider name.
        model: Embedding model name.
        url: Provider endpoint; ``None`` keeps the client's own setting.
        timeout: Seconds per request; ``None`` keeps the client's own setting.
        spare_gpu: Leave the GPU to the models already on it (Ollama only):
            a model already loaded is used where it is, as it is; one that is
            not loads on the CPU while another model holds GPU memory, and
            normally otherwise. ``False`` leaves placement to the server.
        keep_alive: How long the server keeps the embedding model loaded.
        num_thread: CPU threads for the model; ``None`` lets the server decide.
        batch_size: Units per embedding request.
        oversize_policy: What to do with a unit longer than the context:
            ``"split"`` embeds it in pieces and averages them, ``"error"``
            raises.
        isolate_ratio: Units whose estimated tokens exceed this fraction of the
            context are sent alone, outside batches.
        cache_sidecar: Store embeddings in a file next to the input document.
        max_reported_context: Largest context taken from the provider for a
            model without a profile. Providers often report the whole window
            of the architecture, and Ollama reserves memory for all of
            ``num_ctx``, so a larger value is capped.
        models: Per-model profiles. A model name is looked up exactly, then
            without its ``:tag``, then by the longest profile name it starts
            with.
    """

    provider: str = "ollama"
    model: str = "bge-m3"
    url: str | None = None
    timeout: int | None = None
    spare_gpu: bool = True
    keep_alive: str | int = "1m"
    num_thread: int | None = None
    batch_size: int = 32
    oversize_policy: str = "split"
    isolate_ratio: float = 0.8
    cache_sidecar: bool = False
    max_reported_context: int = 8192
    models: dict[str, ModelProfile] = field(default_factory=_default_model_profiles)

    def profile(self, model: str | None = None) -> tuple[ModelProfile, bool]:
        """Return the profile of a model and whether it was found.

        Args:
            model: Model name; defaults to :attr:`model`.

        Returns:
            The matching profile, or a default profile with no prefixes and a
            conservative context when none matches, and a flag telling which.
        """
        key = self.profile_key(model)
        if key is None:
            return ModelProfile(), False
        return self.models[key], True

    def effective_profile(
        self, model: str | None = None, reported: int | None = None, reason: str = "",
    ) -> tuple[ModelProfile, str | None]:
        """The profile actually used for a model, and a note when it has no profile.

        A model with a profile uses it as is. A model without one has no
        prefixes and the context the provider reports, capped at
        :attr:`max_reported_context`, or a conservative default when the
        provider reports none.

        Args:
            model: Model name; defaults to :attr:`model`.
            reported: Context the provider reports for the model, if known.
            reason: Why the context is unknown, for the note.

        Returns:
            The profile, and ``None`` for a model with a profile or else a
            one-line note saying what is assumed.
        """
        profile, found = self.profile(model)
        if found:
            return profile, None
        name = model or self.model
        if reported:
            context = min(reported, self.max_reported_context)
            profile = replace(profile, context_tokens=context)
            source = f"as reported by '{self.provider}'"
            if reported > context:
                source = f"'{self.provider}' reports {reported}, capped by embedding.max_reported_context"
            return profile, f"No profile for embedding model '{name}': no prefixes, context of {context} tokens ({source})."
        why = reason or f"not reported by '{self.provider}'"
        return profile, (f"No profile for embedding model '{name}': no prefixes, context assumed "
                         f"{profile.context_tokens} tokens ({why}).")

    def profile_key(self, model: str | None = None) -> str | None:
        """Key of the profile that applies to a model, or ``None``.

        The exact name wins, then the name without its tag
        (``bge-m3:latest``), then the longest profile key the name starts with
        (``bge-m3-custom:q8`` uses ``bge-m3``). So ``embeddinggemma-2:270m`` finds
        ``embeddinggemma-2`` and ``embeddinggemma:latest`` finds ``embeddinggemma``.
        """
        name = model or self.model
        if name in self.models:
            return name
        base = name.split(":", 1)[0]
        if base in self.models:
            return base
        candidates = [key for key in self.models if base.startswith(key)]
        return max(candidates, key=len) if candidates else None


@dataclass
class SegmentationSettings:
    """How the text is split into sections and units.

    Attributes:
        default_language: Language used when detection is inconclusive.
        max_section_tokens: A section (or a document without headings) longer
            than this is split into synthetic sections.
        min_section_units: Smallest synthetic section, in units.
        split_list_items: Split each list item into sentences like a
            paragraph; ``False`` keeps every item as one unit.
        reference_headings: Heading titles that mark a reference section
            (bibliography, external links...), compared after normalisation
            (case, accents, numbering, markup and a final colon ignored);
            ``None`` uses the built-in multilingual list.
    """

    default_language: str = "en"
    max_section_tokens: int = 1200
    min_section_units: int = 3
    split_list_items: bool = True
    reference_headings: list[str] | None = None


@dataclass
class LanguageProfile:
    """Per-language resources.

    Attributes:
        token_chars: Average characters per token, used by the token estimate.
        abbreviations: Abbreviations that do not end a sentence (without the
            final period, lower case); ``None`` uses the built-in list.
        connectives: Opening words that make a unit dependent on the previous
            one (lower case); ``None`` uses the built-in list.
    """

    token_chars: float = 4.0
    abbreviations: list[str] | None = None
    connectives: list[str] | None = None


def _default_languages() -> dict[str, LanguageProfile]:
    return {
        "en": LanguageProfile(token_chars=4.4),
        "it": LanguageProfile(token_chars=3.9),
    }


@dataclass
class StateSettings:
    """Retention of results for ``expand``.

    Attributes:
        sidecar: Also save each result to a file next to the input document.
        max_results: Results kept in memory; the oldest are dropped first.
    """

    sidecar: bool = False
    max_results: int = 64


def _default_selection() -> SelectionParams:
    return SelectionParams(budget=BudgetSpec(length=DEFAULT_LENGTH))


@dataclass
class SkimSettings:
    """All settings of Skim.

    Attributes:
        embedding: Embedding provider, model and request options.
        implementation: Vector implementation: ``"auto"`` (numpy when
            installed), ``"python"`` or ``"numpy"``.
        segmentation: Sectioning and unit splitting.
        languages: Per-language resources, keyed by language code.
        selection: Default selection parameters, the same for every model
            and call: a length preset is resolved per model and per call by
            :meth:`resolve_budget`.
        state: Retention of results for ``expand``.
    """

    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    implementation: str = "auto"
    segmentation: SegmentationSettings = field(default_factory=SegmentationSettings)
    languages: dict[str, LanguageProfile] = field(default_factory=_default_languages)
    selection: SelectionParams = field(default_factory=_default_selection)
    state: StateSettings = field(default_factory=StateSettings)

    def selection_defaults(self) -> SelectionParams:
        """A fresh copy of the default selection parameters."""
        return replace(self.selection, budget=replace(self.selection.budget),
                       atomic_policies=dict(self.selection.atomic_policies))

    def length_targets(self, model: str | None = None) -> dict[str, float]:
        """Coverage target of each length preset for a model without a query.

        Args:
            model: Embedding model name; defaults to ``embedding.model``.

        Returns:
            The profile's targets, or :data:`DEFAULT_LENGTH_TARGETS` for a
            model without a profile or without targets.
        """
        profile, _found = self.embedding.profile(model)
        return dict(profile.length_targets or DEFAULT_LENGTH_TARGETS)

    def requested_budget(self, budget: BudgetSpec) -> BudgetSpec:
        """The budget a call asks for: ``budget``, else the settings' one, else the :data:`DEFAULT_LENGTH` preset."""
        for candidate in (budget, self.selection.budget):
            if candidate.mode is not None:
                return replace(candidate)
        return BudgetSpec(length=DEFAULT_LENGTH)

    def resolve_budget(self, budget: BudgetSpec, model: str | None = None, has_query: bool = False) -> BudgetSpec:
        """Turn the requested budget into the one the selection applies.

        An empty budget is first replaced as :meth:`requested_budget` says.
        Without a query a length preset becomes the model's coverage target
        (see :meth:`length_targets`); with one it becomes a ceiling from
        :data:`QUERY_LENGTH_RATIOS`, the same for every model. Any other
        budget is returned unchanged.

        Args:
            budget: The requested budget, possibly empty.
            model: Embedding model name; defaults to ``embedding.model``.
            has_query: Whether the call has a query.

        Returns:
            A budget with ``ratio``, ``max_tokens`` or ``min_coverage`` set.
        """
        budget = self.requested_budget(budget)
        if budget.length is None:
            return budget
        if has_query:
            return BudgetSpec(ratio=QUERY_LENGTH_RATIOS[budget.length])
        return BudgetSpec(min_coverage=self.length_targets(model)[budget.length])

    @classmethod
    def load(cls, path: str | Path | None = None) -> SkimSettings:
        """Load settings from a JSON file, falling back to defaults.

        Args:
            path: Path of the file. ``None`` looks for ``config.json`` in the
                current directory, then at the project root.

        Returns:
            The validated settings.

        Raises:
            ConfigurationError: The file is not valid JSON or holds an invalid
                value.
            FileNotFoundError: An explicit ``path`` does not exist.
        """
        resolved = resolve_config_path(path)
        if resolved is None:
            return cls()
        try:
            with open(resolved, encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"{resolved} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigurationError(f"{resolved} must contain a JSON object.")
        settings = _build(cls, data, str(resolved))
        settings.validate()
        return settings

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str = "settings") -> SkimSettings:
        """Build validated settings from a dict shaped like ``config.json``.

        Args:
            data: The settings, with the same keys as the file.
            source: Name used in warnings about unknown keys.

        Returns:
            The validated settings.
        """
        settings = _build(cls, data, source)
        settings.validate()
        return settings

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as nested JSON-compatible dicts."""
        return asdict(self)

    def save(self, path: str | Path) -> None:
        """Validate the settings and write them as a JSON file.

        Every key is written, in the layout of ``config.json.example``. Keys of
        the previous file that Skim does not know are not kept.

        Args:
            path: Path of the file to write.

        Raises:
            ConfigurationError: A value is invalid; nothing is written.
            OSError: The file cannot be written.
        """
        self.validate()
        target = Path(path)
        content = json.dumps(self.to_dict(), indent=4, ensure_ascii=False) + "\n"
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)
        log_save(f"Settings saved to {target}")

    def validate(self) -> None:
        """Check every value.

        Raises:
            ConfigurationError: A value is out of range or unknown.
        """
        emb = self.embedding
        if not isinstance(emb.spare_gpu, bool):
            raise ConfigurationError(f"embedding.spare_gpu must be true or false, got {emb.spare_gpu!r}.")
        _check_choice("embedding.oversize_policy", emb.oversize_policy, OVERSIZE_POLICIES)
        _check_choice("implementation", self.implementation, IMPLEMENTATIONS)
        if not emb.provider or not emb.model:
            raise ConfigurationError("embedding.provider and embedding.model must not be empty.")
        _check_positive("embedding.batch_size", emb.batch_size)
        _check_positive("embedding.max_reported_context", emb.max_reported_context)
        if not 0 < emb.isolate_ratio <= 1:
            raise ConfigurationError(f"embedding.isolate_ratio must be in (0, 1], got {emb.isolate_ratio}.")
        for name, profile in emb.models.items():
            _check_positive(f"embedding.models.{name}.context_tokens", profile.context_tokens)
            if profile.length_targets is not None:
                _check_length_targets(f"embedding.models.{name}.length_targets", profile.length_targets)
        seg = self.segmentation
        _check_positive("segmentation.max_section_tokens", seg.max_section_tokens)
        _check_positive("segmentation.min_section_units", seg.min_section_units)
        if not isinstance(seg.split_list_items, bool):
            raise ConfigurationError(
                f"segmentation.split_list_items must be true or false, got {seg.split_list_items!r}."
            )
        if seg.reference_headings is not None and (
            not isinstance(seg.reference_headings, list)
            or not all(isinstance(h, str) and h.strip() for h in seg.reference_headings)
        ):
            raise ConfigurationError(
                "segmentation.reference_headings must be null or a list of non-empty strings, "
                f"got {seg.reference_headings!r}."
            )
        if seg.default_language not in self.languages:
            raise ConfigurationError(
                f"segmentation.default_language '{seg.default_language}' has no entry in languages."
            )
        for code, lang in self.languages.items():
            if lang.token_chars <= 0:
                raise ConfigurationError(f"languages.{code}.token_chars must be positive, got {lang.token_chars}.")
        _check_positive("state.max_results", self.state.max_results)
        try:
            self.selection.validate()
        except ParameterError as exc:
            raise ConfigurationError(f"selection: {exc}") from exc


def _check_length_targets(where: str, targets: Any) -> None:
    """Check a profile's length targets: the three presets, in (0, 1], strictly increasing."""
    if not isinstance(targets, dict) or set(targets) != set(LENGTHS):
        raise ConfigurationError(f"{where} must give exactly {', '.join(LENGTHS)}, got {targets!r}.")
    values = [targets[name] for name in LENGTHS]
    for name, value in zip(LENGTHS, values):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
            raise ConfigurationError(f"{where}.{name} must be in (0, 1], got {value!r}.")
    if not values[0] < values[1] < values[2]:
        raise ConfigurationError(f"{where} must increase from short to long, got {values}.")


def resolve_config_path(path: str | Path | None = None) -> Path | None:
    """Find the settings file.

    Args:
        path: Explicit path; it must exist.

    Returns:
        The explicit path, else ``config.json`` in the current directory, else
        ``config.json`` at the project root, else ``None``.

    Raises:
        FileNotFoundError: An explicit ``path`` does not exist.
    """
    if path is not None:
        explicit = Path(path)
        if not explicit.is_file():
            raise FileNotFoundError(f"Settings file not found: {explicit}")
        return explicit
    for candidate in (Path.cwd() / CONFIG_FILENAME, _PROJECT_ROOT / CONFIG_FILENAME):
        if candidate.is_file():
            return candidate
    return None


def _check_choice(name: str, value: Any, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ConfigurationError(f"{name} must be one of {choices}, got {value!r}.")


def _check_positive(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer, got {value!r}.")


_RETIRED_PROFILE_KEYS = frozenset({"selection", "query_selection"})


def _build(cls: type, data: Any, where: str) -> Any:
    """Build dataclass ``cls`` from ``data``, recursing into nested dataclasses."""
    if not isinstance(data, dict):
        raise ConfigurationError(f"{where} must be a JSON object, got {type(data).__name__}.")
    if cls is ModelProfile:
        retired = sorted(set(data) & _RETIRED_PROFILE_KEYS)
        if retired:
            raise ConfigurationError(
                f"{where}: {', '.join(retired)} is no longer supported; a profile gives its coverage target "
                "per length preset in length_targets."
            )
    hints = typing.get_type_hints(cls)
    by_name = {f.name: f for f in fields(cls)}
    return cls(**{name: _convert(hints[name], by_name[name], value, f"{where}.{name}")
                  for name, value in known_fields(cls, data, where).items()})


def _field_default(fld: Any) -> Any:
    if fld.default_factory is not MISSING:
        return fld.default_factory()
    if fld.default is not MISSING:
        return fld.default
    return None


def _convert(hint: Any, fld: Any, value: Any, where: str) -> Any:
    if is_dataclass(hint):
        # a section starts from the field's own default, so a key it leaves out keeps that default
        default = _field_default(fld)
        if isinstance(value, dict) and is_dataclass(default):
            value = {**asdict(default), **value}
        return _build(hint, value, where)
    origin = typing.get_origin(hint)
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigurationError(f"{where} must be a JSON object.")
        _key_type, value_type = typing.get_args(hint)
        merged = dict(_field_default(fld) or {})
        for key, entry in value.items():
            if is_dataclass(value_type):
                base = asdict(merged[key]) if key in merged else {}
                if not isinstance(entry, dict):
                    raise ConfigurationError(f"{where}.{key} must be a JSON object.")
                base.update(entry)
                merged[key] = _build(value_type, base, f"{where}.{key}")
            else:
                merged[key] = entry
        return merged
    return value
