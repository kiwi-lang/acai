"""Provider and model configuration dataclasses + persistence."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field


# ---------------------------------------------------------------------------
# ModelConfig — per-model settings within a provider
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """A single model offered by a provider.

    ``max_tokens`` / ``context_window`` of 0 mean "inherit from the
    provider-level defaults".  ``cost_weight`` and ``smart_weight``
    are user-assigned relative scores (1-100) for future routing.
    """

    name: str = ""
    slug: str = ""
    max_tokens: int = 0
    context_window: int = 0
    cost_weight: int = 10
    smart_weight: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        return cls(
            name=d.get("name", ""),
            slug=d.get("slug", ""),
            max_tokens=int(d.get("max_tokens", 0)),
            context_window=int(d.get("context_window", 0)),
            cost_weight=int(d.get("cost_weight", 10)),
            smart_weight=int(d.get("smart_weight", 10)),
        )


def _model_to_slug(model: str) -> str:
    """Derive a short slug from a model path like ``Org/Model-Name``."""
    return model.rsplit("/", 1)[-1].lower().replace("_", "-")


# ---------------------------------------------------------------------------
# ModelSetEntry / ModelSet — named pools of models for routing
# ---------------------------------------------------------------------------

COMPLEXITY_LEVELS = ("low", "medium", "high")


@dataclass
class ModelSetEntry:
    """A single model available for routing within a :class:`ModelSet`.

    Pricing is in US dollars per million tokens (input and output
    separately).  ``complexity_min`` declares the minimum task complexity
    this model is suitable for — a model marked ``"high"`` will only be
    selected when the task complexity is ``"high"``.
    """

    provider: str = ""
    model: str = ""
    price_input: float = 0.0
    price_output: float = 0.0
    complexity_min: str = "low"

    @classmethod
    def from_dict(cls, d: dict) -> ModelSetEntry:
        return cls(
            provider=d.get("provider", ""),
            model=d.get("model", ""),
            price_input=float(d.get("price_input", 0.0)),
            price_output=float(d.get("price_output", 0.0)),
            complexity_min=d.get("complexity_min", "low"),
        )


@dataclass
class ModelSet:
    """A named collection of model entries used for automatic routing.

    When ``default`` is ``True`` this set is used for agents that don't
    explicitly specify a model set.
    """

    name: str = ""
    default: bool = False
    entries: list[ModelSetEntry] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> ModelSet:
        raw_entries = d.get("entries", [])
        entries = [
            ModelSetEntry.from_dict(e) if isinstance(e, dict) else e
            for e in raw_entries
        ]
        return cls(
            name=d.get("name", ""),
            default=bool(d.get("default", False)),
            entries=entries,
        )


# ---------------------------------------------------------------------------
# Tool-call parser heuristics (used by the default vLLM launch template)
# ---------------------------------------------------------------------------

_MODEL_PARSER_MAP: list[tuple[str, str]] = [
    # Qwen3 *Coder* (incl. Qwen3-Coder-Next-FP8): vLLM's ``qwen3_coder`` parser matches
    # the tokenizer sentinels for ``<tool_call>`` / ``<function=…>``.  ``qwen3_xml`` is
    # the generic streaming XML parser and can miss or mis-handle coder-only models.
    ("qwen3-coder", "qwen3_coder"),
    ("qwen3_coder", "qwen3_coder"),
    ("qwen3.5-coder", "qwen3_coder"),
    ("qwen3_5_coder", "qwen3_coder"),
    ("qwen3", "hermes"),
    ("qwen2.5", "hermes"),
    ("qwen2", "hermes"),
    ("qwq", "hermes"),
    # Gemma
    ("gemma-4", "gemma4"),
    ("gemma4", "gemma4"),
    ("gemma-3", "hermes"),
    ("gemma-2", "hermes"),
    ("gemma3", "hermes"),
    ("gemma2", "hermes"),
    # Llama
    ("llama-4", "llama4_pythonic"),
    ("llama-3", "llama3_json"),
    # Mistral / Codestral
    ("mistral", "mistral"),
    ("codestral", "mistral"),
    # DeepSeek
    ("deepseek-v3.1", "deepseek_v31"),
    ("deepseek-v3", "deepseek_v3"),
    ("deepseek-r1", "deepseek_v3"),
    # IBM Granite
    ("granite-4", "granite4"),
    ("granite-3", "granite"),
    # GLM
    ("glm-4.7", "glm47"),
    ("glm-4.6", "glm45"),
    ("glm-4.5", "glm45"),
    # Others
    ("kimi-k2", "kimi_k2"),
    ("minimax", "minimax"),
    ("olmo-3", "olmo3"),
    ("hunyuan", "hunyuan_a13b"),
    ("hermes", "hermes"),
]

_MODEL_REASONING_PARSER_MAP: list[tuple[str, str]] = [
    ("gemma-4", "gemma4"),
    ("gemma4", "gemma4"),
    ("qwen3", "qwen3"),
    ("qwq", "deepseek_r1"),
    ("deepseek-r1", "deepseek_r1"),
    ("deepseek-v3", "deepseek_v3"),
    ("granite-3.2", "granite"),
    ("granite-4", "granite"),
    ("glm-4.7", "glm47"),
    ("glm-4.6", "glm45"),
    ("glm-4.5", "glm45"),
    ("glm-4", "glm45"),
    ("hunyuan", "hunyuan_a13b"),
    ("olmo-3", "olmo3"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("gpt-5.5", "openai"),
    ("claude", "anthropic"),
]


def _guess_tool_parser(model: str) -> str:
    lower = model.lower().replace("/", "-").replace("_", "-")
    for pattern, parser in _MODEL_PARSER_MAP:
        if pattern in lower:
            return parser
    return "hermes"


def _guess_reasoning_parser(model: str) -> str | None:
    """Return the reasoning parser name for *model*, or ``None`` if not a reasoning model."""
    lower = model.lower().replace("/", "-").replace("_", "-")
    # Do not pair the *chat* Qwen3 reasoning parser with Coder / Coder-Next models:
    # the id substring ``qwen3`` matches ``qwen3-coder-next``, but ``--reasoning-parser
    # qwen3`` breaks or races with the coder tool stream (XML tool calls stay in text).
    if "qwen" in lower and "coder" in lower:
        return None
    for pattern, parser in _MODEL_REASONING_PARSER_MAP:
        if pattern in lower:
            return parser
    return None


def _default_vllm_template(model: str) -> str:
    """Build the default vLLM launch template for a given model."""
    lower = model.lower().replace("/", "-")
    parser = _guess_tool_parser(model)
    parts = [
        "vllm serve {model}",
        "--host {server_host}",
        "--served-model-name {slug}",
        "--port {server_port}",
        "--enable-auto-tool-choice",
        f"--tool-call-parser {parser}",
        "--enable-prefix-caching",
        "--kv-cache-dtype fp8",
        "--max-num-seqs 1",
    ]

    reasoning_parser = _guess_reasoning_parser(model)
    if reasoning_parser:
        parts.append(f"--reasoning-parser {reasoning_parser}")

    if "qwen3-coder" in lower:
        parts += [
            "--max-model-len 170000",
            "--gpu-memory-utilization 0.90",
            "--attention-backend flashinfer",
        ]
    elif "gemma-4" in lower or "gemma4" in lower:
        parts.append("--quantization fp8")

    return " ".join(parts)


_DEFAULT_TEMPLATES: dict[str, str] = {
    "llamacpp": "llama-server -m {model} --host {server_host} --port {server_port}",
    "local": "llama-server -m {model} --host {server_host} --port {server_port}",
}


# ---------------------------------------------------------------------------
# ProviderConfig
# ---------------------------------------------------------------------------

@dataclass
class ProviderConfig:
    """An LLM provider -- local server or remote API.

    ``launch_template`` is a Python format string resolved via
    ``template.format(**asdict(self))``.  When empty, a backend-specific
    default is used (vLLM, llama.cpp).  When no default exists for the
    backend the provider is treated as *unmanaged* (remote endpoint).

    ``models`` is an ordered list of :class:`ModelConfig` entries.
    Position 0 is the default model.  Provider-level ``max_tokens``
    and ``context_window`` act as fallbacks when a model's value is 0.
    """

    name: str = ""
    backend: str = "openai"
    endpoint: str = ""
    api_key: str = ""
    server_port: int = 9123
    server_host: str = "0.0.0.0"
    launch_template: str = ""
    max_tokens: int = 4096
    temperature: float = 1.0
    context_window: int = 128000
    priority: int = 0
    models: list[ModelConfig] = field(default_factory=list)
    # what the server does: chat (default), embedding, image, tts.  Only chat
    # providers are picked for conversations.
    kind: str = "chat"
    # share of the GPU memory the server takes (0: from the launch command's
    # --gpu-memory-utilization), for the hub's memory budget
    gpu_memory: float = 0.0
    # backend-specific settings (ComfyUI: workflow, models, placeholder values, needs)
    extra: dict = field(default_factory=dict)
    # LoRA adapters loaded at start-up: [{"name": ..., "path": ..., "scale": 1.0}].
    # Agents pick one per request (model option ``lora``); see acai.provider.sampling.
    loras: list = field(default_factory=list)
    # vLLM --max-lora-rank (0: server default)
    lora_max_rank: int = 0

    def __post_init__(self):
        if not self.endpoint and self.server_port:
            self.endpoint = f"http://127.0.0.1:{self.server_port}"

    # -- model helpers -----------------------------------------------------

    @property
    def default_model(self) -> ModelConfig | None:
        return self.models[0] if self.models else None

    @property
    def model_slug(self) -> str:
        m = self.default_model
        return m.slug if m else ""

    @property
    def model(self) -> str:
        """Backward-compat: return the default model's name (or slug)."""
        m = self.default_model
        if not m:
            return ""
        return m.name or m.slug

    @property
    def slug(self) -> str:
        """Backward-compat alias for :attr:`model_slug`."""
        return self.model_slug

    def get_model(self, slug: str) -> ModelConfig | None:
        for m in self.models:
            if m.slug == slug:
                return m
        return None

    def resolve_model(self, model: ModelConfig) -> ModelConfig:
        """Return a copy with zeros filled from provider defaults."""
        return ModelConfig(
            name=model.name,
            slug=model.slug,
            max_tokens=model.max_tokens or self.max_tokens,
            context_window=model.context_window or self.context_window,
            cost_weight=model.cost_weight,
            smart_weight=model.smart_weight,
        )

    # -- command building --------------------------------------------------

    def build_command(self) -> str:
        """Return the resolved server launch command, or ``""`` if unmanaged."""
        d = asdict(self)
        m = self.default_model
        if m:
            d["model"] = m.name or m.slug
            d["slug"] = m.slug
        else:
            d.setdefault("model", "")
            d.setdefault("slug", "")
        from acai.provider.sampling import lora_launch_args

        d["lora_args"] = lora_launch_args(self.backend, self.loras, max_rank=self.lora_max_rank)
        if self.launch_template:
            # a custom template places the adapters itself with {lora_args}
            return self.launch_template.format(**d)
        cmd = ""
        if self.backend == "vllm" and d.get("model"):
            cmd = _default_vllm_template(d["model"]).format(**d)
        else:
            tpl = _DEFAULT_TEMPLATES.get(self.backend, "")
            if tpl:
                cmd = tpl.format(**d)
        if cmd and d["lora_args"]:
            cmd = f"{cmd} {d['lora_args']}"
        return cmd

    @property
    def managed(self) -> bool:
        """True when this provider requires a local server process."""
        return bool(self.build_command())

    @property
    def supports_thinking(self) -> bool:
        """True when the model behind this provider supports native thinking."""
        m = self.default_model
        identifier = (m.slug if m else "") or (m.name if m else "")
        return _guess_reasoning_parser(identifier) is not None if identifier else False

    # -- serialization -----------------------------------------------------

    @classmethod
    def from_dict(cls, d: dict) -> ProviderConfig:
        raw_models = d.get("models")
        if isinstance(raw_models, list):
            models = [ModelConfig.from_dict(m) if isinstance(m, dict) else m for m in raw_models]
        else:
            old_model = d.get("model", "")
            old_slug = d.get("slug", "")
            if old_model or old_slug:
                models = [ModelConfig(
                    name=old_model,
                    slug=old_slug or _model_to_slug(old_model) if old_model else "",
                )]
            else:
                models = []
        return cls(
            name=d.get("name", ""),
            backend=d.get("backend", "openai"),
            endpoint=d.get("endpoint", ""),
            api_key=d.get("api_key", ""),
            server_port=int(d.get("server_port", 9123)),
            server_host=str(d.get("server_host", "0.0.0.0") or "0.0.0.0"),
            launch_template=d.get("launch_template", d.get("server_command", "")),
            max_tokens=int(d.get("max_tokens", 4096)),
            temperature=float(d.get("temperature", 1.0)),
            context_window=int(d.get("context_window", 128000)),
            priority=int(d.get("priority", 0)),
            models=models,
            kind=str(d.get("kind") or "chat"),
            gpu_memory=float(d.get("gpu_memory") or 0.0),
            extra=dict(d.get("extra") or {}),
            loras=[dict(lo) for lo in (d.get("loras") or []) if isinstance(lo, dict)],
            lora_max_rank=int(d.get("lora_max_rank") or 0),
        )


# ---------------------------------------------------------------------------
# Provider construction from global config
# ---------------------------------------------------------------------------

def _default_provider() -> ProviderConfig:
    """Build a single default provider from ``llm.*`` config keys (backward compat)."""
    from acai.orchestrator.config import option

    model_name = option("llm.model", str, "Qwen/Qwen3-Coder-Next-FP8") or ""
    model_slug = option("llm.slug", str, "") or (_model_to_slug(model_name) if model_name else "")
    return ProviderConfig(
        name=model_slug or _model_to_slug(model_name),
        backend=option("llm.backend", str, "vllm") or "vllm",
        endpoint=option("llm.endpoint", str, "") or "",
        api_key=option("llm.api_key", str, "") or "",
        server_port=option("llm.server_port", int, 9123) or 9123,
        server_host=option("llm.server_host", str, "0.0.0.0") or "0.0.0.0",
        launch_template=option("llm.server_command", str, "") or "",
        max_tokens=option("llm.max_tokens", int, 4096) or 4096,
        temperature=option("llm.temperature", float, 1.0) or 1.0,
        context_window=option("llm.context_window", int, 128000) or 128000,
        priority=100,
        models=[ModelConfig(name=model_name, slug=model_slug)] if model_name or model_slug else [],
    )


def _load_providers_from_global() -> list[ProviderConfig]:
    """Read the ``providers`` list from the global config dict."""
    from acai.orchestrator.config import config_global

    config = config_global.get() or {}
    raw = config.get("providers")
    if not isinstance(raw, list):
        return []
    return [ProviderConfig.from_dict(d) for d in raw if isinstance(d, dict)]


def _load_model_sets_from_global() -> list[ModelSet]:
    """Read the ``model_sets`` list from the global config dict."""
    from acai.orchestrator.config import config_global

    config = config_global.get() or {}
    raw = config.get("model_sets")
    if not isinstance(raw, list):
        return []
    return [ModelSet.from_dict(d) for d in raw if isinstance(d, dict)]


# ---------------------------------------------------------------------------
# Provider persistence (workspace/acai.yaml)
# ---------------------------------------------------------------------------

def _yaml_path(workspace: str) -> str:
    return os.path.join(os.path.abspath(workspace), "acai.yaml")


def load_providers(workspace: str) -> list[ProviderConfig]:
    """Read the ``providers`` list from ``workspace/acai.yaml``."""
    path = _yaml_path(workspace)
    if not os.path.isfile(path):
        return []
    import yaml

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw = data.get("providers")
    if not isinstance(raw, list):
        return []
    return [ProviderConfig.from_dict(d) for d in raw if isinstance(d, dict)]


def _provider_to_dict(p: ProviderConfig) -> dict:
    """Serialize a ProviderConfig to a clean dict for YAML."""
    d: dict = {
        "name": p.name,
        "backend": p.backend,
        "endpoint": p.endpoint,
        "api_key": p.api_key,
        "server_port": p.server_port,
        "server_host": p.server_host,
        "launch_template": p.launch_template,
        "max_tokens": p.max_tokens,
        "temperature": p.temperature,
        "context_window": p.context_window,
        "priority": p.priority,
    }
    if p.kind and p.kind != "chat":
        d["kind"] = p.kind
    if p.gpu_memory:
        d["gpu_memory"] = p.gpu_memory
    if p.extra:
        d["extra"] = p.extra
    if p.models:
        d["models"] = [asdict(m) for m in p.models]
    return d


def save_providers(workspace: str, providers: list[ProviderConfig]) -> None:
    """Write back only the ``providers`` section of ``workspace/acai.yaml``.

    Preserves any other top-level keys the user may have set.
    """
    import yaml

    path = _yaml_path(workspace)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    existing: dict = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}

    existing["providers"] = [_provider_to_dict(p) for p in providers]

    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(existing, f, default_flow_style=False, sort_keys=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Model set persistence (workspace/acai.yaml)
# ---------------------------------------------------------------------------

def _model_set_entry_to_dict(e: ModelSetEntry) -> dict:
    return {
        "provider": e.provider,
        "model": e.model,
        "price_input": e.price_input,
        "price_output": e.price_output,
        "complexity_min": e.complexity_min,
    }


def _model_set_to_dict(ms: ModelSet) -> dict:
    d: dict = {"name": ms.name, "default": ms.default}
    if ms.entries:
        d["entries"] = [_model_set_entry_to_dict(e) for e in ms.entries]
    return d


def load_model_sets(workspace: str) -> list[ModelSet]:
    """Read the ``model_sets`` list from ``workspace/acai.yaml``."""
    path = _yaml_path(workspace)
    if not os.path.isfile(path):
        return []
    import yaml

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw = data.get("model_sets")
    if not isinstance(raw, list):
        return []
    return [ModelSet.from_dict(d) for d in raw if isinstance(d, dict)]


def save_model_sets(workspace: str, model_sets: list[ModelSet]) -> None:
    """Write back only the ``model_sets`` section of ``workspace/acai.yaml``."""
    import yaml

    path = _yaml_path(workspace)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    existing: dict = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}

    existing["model_sets"] = [_model_set_to_dict(ms) for ms in model_sets]

    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(existing, f, default_flow_style=False, sort_keys=False)
    os.replace(tmp, path)
