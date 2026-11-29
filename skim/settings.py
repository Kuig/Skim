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
from skim.logger import log_save, log_warning
from skim.models import BudgetSpec, SelectionParams

__all__ = [
    "CONFIG_FILENAME",
    "DEVICES",
    "IMPLEMENTATIONS",
    "OVERSIZE_POLICIES",
    "ModelProfile",
    "EmbeddingSettings",
    "SegmentationSettings",
    "LanguageProfile",
    "StateSettings",
    "SkimSettings",
    "resolve_config_path",
    "apply_selection",
    "apply_to_client",
]

CONFIG_FILENAME = "config.json"
DEVICES: tuple[str, ...] = ("cpu", "gpu")
IMPLEMENTATIONS: tuple[str, ...] = ("auto", "python", "numpy")
OVERSIZE_POLICIES: tuple[str, ...] = ("split", "error")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_UNKNOWN_MODEL_CONTEXT = 2048


@dataclass
class ModelProfile:
    """Per-model embedding settings.

    Attributes:
        document_prefix: Text prepended to every unit before embedding.
        query_prefix: Text prepended to the query before embedding.
        context_tokens: Context window of the model, in tokens. Sent to Ollama
            as ``num_ctx`` and used to keep over-long units out of batches.
        selection: Default selection parameters calibrated for the model, a
            partial ``selection`` section (``budget`` given whole). They apply
            over the built-in defaults, and keys present in the file's own
            ``selection`` section override them.
        query_selection: Defaults calibrated for calls with a query, in the
            same partial form. With a query they apply over every
            ``selection`` layer, the file's included; the file's own
            ``query_selection`` overrides them.
    """

    document_prefix: str = ""
    query_prefix: str = ""
    context_tokens: int = _UNKNOWN_MODEL_CONTEXT
    selection: dict[str, Any] = field(default_factory=dict)
    query_selection: dict[str, Any] = field(default_factory=dict)


_GEMMA_DOCUMENT_PREFIX = "title: none | text: "
_GEMMA_QUERY_PREFIX = "task: search result | query: "


def _calibrated(min_coverage: float) -> dict[str, Any]:
    """Selection defaults calibrated without a query: section topic, ``tau`` 3, the model's coverage target."""
    return {"theme_mode": "section", "tau": 3.0, "budget": {"min_coverage": min_coverage},
            "dependency_penalty": 1.0, "lexical_weight": 0.5}


def _calibrated_query() -> dict[str, Any]:
    """Selection defaults calibrated with a query: the query topic, ``tau`` 0.3 with rank, a 30% ceiling."""
    return {"theme_mode": None, "tau": 0.3, "relevance_normalization": "rank", "budget": {"ratio": 0.3}}


def _default_model_profiles() -> dict[str, ModelProfile]:
    return {
        "bge-m3": ModelProfile(
            context_tokens=8192,
            selection=_calibrated(0.87),
            query_selection=_calibrated_query(),
        ),
        # EmbeddingGemma v1 (embeddinggemma:latest, :300m)
        "embeddinggemma": ModelProfile(
            document_prefix=_GEMMA_DOCUMENT_PREFIX,
            query_prefix=_GEMMA_QUERY_PREFIX,
            context_tokens=2048,
            selection=_calibrated(0.84),
            query_selection=_calibrated_query(),
        ),
        # EmbeddingGemma 2: every size shares the text backbone, so one profile serves them all
        "embeddinggemma-2": ModelProfile(
            document_prefix=_GEMMA_DOCUMENT_PREFIX,
            query_prefix=_GEMMA_QUERY_PREFIX,
            context_tokens=2048,
            selection=_calibrated(0.93),
            query_selection=_calibrated_query(),
        ),
        "nomic-embed-text": ModelProfile(
            document_prefix="search_document: ",
            query_prefix="search_query: ",
            context_tokens=8192,
        ),
        "mxbai-embed-large": ModelProfile(
            query_prefix="Represent this sentence for searching relevant passages: ",
            context_tokens=512,
        ),
    }


@dataclass
class EmbeddingSettings:
    """How embeddings are obtained.

    Attributes:
        provider: UnifiedAiClient provider name.
        model: Embedding model name.
        url: Provider endpoint; ``None`` keeps the client's own setting.
        timeout: Seconds per request; ``None`` keeps the client's own setting.
        device: ``"cpu"`` loads the model on CPU only (Ollama ``num_gpu: 0``)
            so that a chat model already in VRAM is not evicted; ``"gpu"``
            leaves placement to the server.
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
    device: str = "cpu"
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
        atomic_chunk_tokens: Tables and code blocks longer than this are
            represented in the coverage by pieces of about this size (rows or
            lines), so a large block weighs as much as the text it holds. The
            block is still kept or cut whole. ``0`` treats every block as one
            unit of coverage.
    """

    default_language: str = "en"
    max_section_tokens: int = 1200
    min_section_units: int = 3
    split_list_items: bool = True
    reference_headings: list[str] | None = None
    atomic_chunk_tokens: int = 40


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


@dataclass
class SkimSettings:
    """All settings of Skim.

    Attributes:
        embedding: Embedding provider, model and request options.
        implementation: Vector implementation: ``"auto"`` (numpy when
            installed), ``"python"`` or ``"numpy"``.
        segmentation: Sectioning and unit splitting.
        languages: Per-language resources, keyed by language code.
        selection: Selection parameters of the file. Only the keys the file
            actually sets take part in :meth:`selection_defaults`; the others
            give way to the model's profile.
        query_selection: Partial selection parameters of the file for calls
            with a query; they apply last, over every other default.
        state: Retention of results for ``expand``.
        explicit_selection: Keys of ``selection`` present in the loaded file
            or dict (internal, never written back).
    """

    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    implementation: str = "auto"
    segmentation: SegmentationSettings = field(default_factory=SegmentationSettings)
    languages: dict[str, LanguageProfile] = field(default_factory=_default_languages)
    selection: SelectionParams = field(default_factory=SelectionParams)
    query_selection: dict[str, Any] = field(default_factory=dict)
    state: StateSettings = field(default_factory=StateSettings)
    explicit_selection: frozenset[str] = field(
        default_factory=frozenset, repr=False, compare=False, metadata={"internal": True}
    )

    def selection_defaults(
        self, model: str | None = None, include_file: bool = True, query: bool = False,
    ) -> SelectionParams:
        """Default selection parameters for a model.

        The built-in defaults, then the model profile's ``selection``, then the
        keys the settings file sets in its own ``selection`` section. For a
        call with a query, the profile's ``query_selection`` follows, then the
        file's ``query_selection``: the more specific layer wins over the more
        general one, and within a layer the file wins over the profile. A
        model without a profile gets the built-in defaults and the file's keys.

        Args:
            model: Embedding model name; defaults to ``embedding.model``.
            include_file: Apply the file's own keys; ``False`` gives the
                model's defaults alone.
            query: Whether the call has a query.

        Returns:
            A fresh :class:`SelectionParams`.
        """
        profile, _found = self.embedding.profile(model)
        params = apply_selection(SelectionParams(), profile.selection, "the model profile")
        for name in (self.explicit_selection if include_file else ()):
            value = getattr(self.selection, name)
            if name == "budget":
                value = replace(value)
            elif name == "atomic_policies":
                value = dict(value)
            setattr(params, name, value)
        if query:
            params = apply_selection(params, profile.query_selection, "the model profile's query_selection")
            if include_file:
                params = apply_selection(params, self.query_selection, "query_selection")
        return params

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
        settings.explicit_selection = _selection_keys(data)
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
        settings.explicit_selection = _selection_keys(data)
        settings.validate()
        return settings

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as nested JSON-compatible dicts."""
        data = asdict(self)
        data.pop("explicit_selection", None)
        return data

    def save(self, path: str | Path) -> None:
        """Validate the settings and write them as a JSON file.

        Every key is written, in the layout of ``config.json.example``, except
        that the ``selection`` section holds only the keys in
        :attr:`explicit_selection`, so the model profiles keep applying to the
        others. Keys of the previous file that Skim does not know are not kept.

        Args:
            path: Path of the file to write.

        Raises:
            ConfigurationError: A value is invalid; nothing is written.
            OSError: The file cannot be written.
        """
        self.validate()
        target = Path(path)
        data = self.to_dict()
        data["selection"] = {key: value for key, value in data["selection"].items() if key in self.explicit_selection}
        content = json.dumps(data, indent=4, ensure_ascii=False) + "\n"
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
        _check_choice("embedding.device", emb.device, DEVICES)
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
            _check_selection(profile.selection, f"embedding.models.{name}.selection")
            _check_selection(profile.query_selection, f"embedding.models.{name}.query_selection", query=True)
        _check_selection(self.query_selection, "query_selection", query=True)
        seg = self.segmentation
        _check_positive("segmentation.max_section_tokens", seg.max_section_tokens)
        _check_positive("segmentation.min_section_units", seg.min_section_units)
        if not isinstance(seg.split_list_items, bool):
            raise ConfigurationError(
                f"segmentation.split_list_items must be true or false, got {seg.split_list_items!r}."
            )
        if isinstance(seg.atomic_chunk_tokens, bool) or not isinstance(seg.atomic_chunk_tokens, int) \
                or seg.atomic_chunk_tokens < 0:
            raise ConfigurationError(
                f"segmentation.atomic_chunk_tokens must be a non-negative integer, got {seg.atomic_chunk_tokens!r}."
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


def _check_selection(overrides: Any, where: str, query: bool = False) -> None:
    """Check a partial selection section over the built-in defaults.

    A section for calls with a query is checked as if a query were given, so
    that the ``query`` and ``mixed`` theme modes are accepted.
    """
    try:
        apply_selection(SelectionParams(), overrides, where).validate("query" if query else None)
    except ParameterError as exc:
        raise ConfigurationError(f"{where}: {exc}") from exc


def apply_selection(params: SelectionParams, overrides: dict[str, Any], where: str) -> SelectionParams:
    """Return a copy of ``params`` with a partial ``selection`` section applied.

    ``budget`` replaces the budget as a whole; ``atomic_policies`` entries are
    merged over the existing ones; every other key replaces its value.

    Raises:
        ConfigurationError: ``overrides`` is not an object, names an unknown
            parameter, or gives a malformed budget.
    """
    if not isinstance(overrides, dict):
        raise ConfigurationError(f"{where} must be a JSON object.")
    result = replace(params, budget=replace(params.budget), atomic_policies=dict(params.atomic_policies))
    known = {f.name for f in fields(SelectionParams)}
    for key, value in overrides.items():
        if key not in known:
            raise ConfigurationError(f"Unknown selection parameter '{key}' in {where}.")
        if key == "budget":
            if not isinstance(value, dict):
                raise ConfigurationError(f"{where}.budget must be a JSON object.")
            result.budget = _build(BudgetSpec, value, f"{where}.budget")
        elif key == "atomic_policies":
            if not isinstance(value, dict):
                raise ConfigurationError(f"{where}.atomic_policies must be a JSON object.")
            result.atomic_policies.update(value)
        else:
            setattr(result, key, value)
    return result


def _selection_keys(data: Any) -> frozenset[str]:
    section = data.get("selection") if isinstance(data, dict) else None
    if not isinstance(section, dict):
        return frozenset()
    known = {f.name for f in fields(SelectionParams)}
    return frozenset(key for key in section if key in known)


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


def _build(cls: type, data: Any, where: str) -> Any:
    """Build dataclass ``cls`` from ``data``, recursing into nested dataclasses."""
    if not isinstance(data, dict):
        raise ConfigurationError(f"{where} must be a JSON object, got {type(data).__name__}.")
    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in fields(cls) if not f.metadata.get("internal")}
    unknown = sorted(set(data) - set(known))
    if unknown:
        log_warning(f"Ignoring unknown keys in {where}: {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        if name not in known:
            continue
        kwargs[name] = _convert(hints[name], known[name], value, f"{where}.{name}")
    return cls(**kwargs)


def _field_default(fld: Any) -> Any:
    if fld.default_factory is not MISSING:
        return fld.default_factory()
    if fld.default is not MISSING:
        return fld.default
    return None


def _convert(hint: Any, fld: Any, value: Any, where: str) -> Any:
    if is_dataclass(hint):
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


_applied: tuple[Any, ...] | None = None


def apply_to_client(settings: EmbeddingSettings) -> None:
    """Register the provider endpoint and timeout with UnifiedAiClient.

    Only ``url`` and ``timeout`` are registered, and only when set: they are
    provider-wide, and leaving them unset keeps whatever the host process
    registered. Model options (device, ``keep_alive``, ``num_ctx``) are never
    registered, because the client would also apply them to chat models; they
    travel with each embedding request instead. Registration happens at most
    once per distinct value.

    Args:
        settings: The embedding settings in force.
    """
    global _applied
    current = (settings.provider, settings.url, settings.timeout)
    if current == _applied:
        return
    options: dict[str, Any] = {}
    if settings.url is not None:
        options["url"] = settings.url
    if settings.timeout is not None:
        options["timeout"] = settings.timeout
    if options:
        from unified_ai_client import configure_provider

        configure_provider(settings.provider, **options)
    _applied = current
