"""Embedders: text → L2-normalised float32 vectors.

* :class:`HashingEmbedder` — deterministic feature hashing (words, bigrams,
  character trigrams).  No model, no download, CPU only: the offline
  baseline and the test fixture.  Lexical, so it shows what a real model
  must beat.
* :class:`OpenAIEmbedder` — any OpenAI-compatible ``/v1/embeddings``
  endpoint (vLLM ``--runner pooling`` with bge-m3 / Qwen3-Embedding, …).
* :class:`LocalEmbedder` — a transformers model **already in the local HF
  cache** (``local_files_only``), on CPU by default.  Never downloads.
* :class:`ProviderEmbedder` — an ``embedding`` provider of the workspace
  (e.g. saved from the Models page): its server is started on demand by the
  hub (:class:`acai.hub.Hub`), behind the GPU guard and memory budget.

:func:`make_embedder` builds one from a spec string:
``hash`` / ``hash:768`` / ``openai:<endpoint>|<model>`` / ``local:<model-id>`` /
``provider:<name>``.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

_WORD = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were will with you your we our can do does how what when where "
    "which who why not no i me my am he she they them his her their there then "
    "so if but about into just also all any some been being did".split()
)


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an ``(n, dim)`` float32 array of unit vectors."""


def _normalise(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class HashingEmbedder:
    """Signed feature hashing with sublinear term frequency."""

    def __init__(self, dim: int = 512):
        self.dim = int(dim)
        self.name = f"hash-{self.dim}"

    def _features(self, text: str) -> dict[str, float]:
        words = _WORD.findall(text.lower())
        feats: dict[str, float] = {}

        def add(key: str, w: float):
            feats[key] = feats.get(key, 0.0) + w

        content = [w for w in words if w not in _STOP]
        for w in content:
            add("w:" + w, 1.0)
            if len(w) >= 4:
                padded = f"#{w}#"
                for i in range(len(padded) - 2):
                    add("c:" + padded[i:i + 3], 0.25)
        for a, b in zip(content, content[1:]):
            add(f"b:{a} {b}", 0.5)
        return feats

    def _bucket(self, key: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for key, tf in self._features(text or "").items():
                idx, sign = self._bucket(key)
                out[row, idx] += sign * (1.0 + math.log(tf)) if tf >= 1 else sign * tf
        return _normalise(out)


class OpenAIEmbedder:
    """OpenAI-compatible ``/v1/embeddings`` client (batched, with retry)."""

    def __init__(self, endpoint: str, model: str, *, api_key: str = "",
                 batch_size: int = 64, dim: int | None = None, timeout: float = 60):
        self.endpoint = endpoint.rstrip("/")
        if self.endpoint.endswith("/v1"):
            self.endpoint = self.endpoint[:-3]
        self.model = model
        self.api_key = api_key
        self.batch_size = batch_size
        self.timeout = timeout
        self.name = f"openai:{model}"
        self._dim = dim

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed(["dimension probe"]).shape[1])
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        from acai.provider.base import post_with_retry

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t or " " for t in texts[i:i + self.batch_size]]
            resp = post_with_retry(
                f"{self.endpoint}/v1/embeddings",
                json={"input": batch, "model": self.model},
                headers=headers, timeout=self.timeout,
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            rows.extend(d["embedding"] for d in data)
        mat = _normalise(np.array(rows, dtype=np.float32).reshape(len(rows), -1))
        if self._dim is None and len(rows):
            self._dim = mat.shape[1]
        return mat


class LocalEmbedder:
    """Mean-pooled transformers encoder from the local cache (no download)."""

    def __init__(self, model_id: str, *, device: str = "cpu", batch_size: int = 16,
                 max_length: int = 512, query_prefix: str = ""):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_id, local_files_only=True).to(device).eval()
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.query_prefix = query_prefix
        self.name = f"local:{model_id}"
        self.dim = int(self.model.config.hidden_size)

    def embed(self, texts: list[str]) -> np.ndarray:
        import torch

        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tokenizer(texts[i:i + self.batch_size], padding=True, truncation=True,
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                outs.append(pooled.float().cpu().numpy())
        return _normalise(np.concatenate(outs) if outs else np.zeros((0, self.dim)))


def _hf_hidden_size(model: str) -> int | None:
    """Embedding width of *model* from ``config.json`` in the local HF cache (no download)."""
    import glob
    import json
    import os

    from acai.orchestrator.env import build_env

    env = build_env()
    cache = env.get("HF_HUB_CACHE") or os.path.join(env.get("HF_HOME") or
        os.path.expanduser("~/.cache/huggingface"), "hub")
    for path in sorted(glob.glob(os.path.join(cache, "models--" + model.replace("/", "--"),
                                              "snapshots", "*", "config.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            continue
        cfg = cfg.get("text_config") or cfg
        for key in ("hidden_size", "d_model", "dim"):
            if isinstance(cfg.get(key), int):
                return cfg[key]
    return None


class ProviderEmbedder:
    """An ``embedding`` provider of *workspace*, started on demand by the hub.

    The index is keyed by the model (``openai:<hf id>``), not the provider
    name, so renaming the provider keeps the index."""

    def __init__(self, name: str, workspace: str):
        from acai.provider.config import load_providers

        prov = next((p for p in load_providers(workspace) if p.name == name), None)
        if prov is None:
            raise ValueError(f"no provider named {name!r} in {workspace}")
        if prov.kind != "embedding":
            raise ValueError(f"provider {name!r} is a {prov.kind} provider, not an embedding one")
        self.provider = prov
        self.workspace = workspace
        self._inner = OpenAIEmbedder(prov.endpoint, prov.model_slug or prov.model)
        self.name = f"openai:{prov.model}"

    def _ready(self) -> None:
        if self.provider.managed:
            from acai.hub import Hub

            # a refused start (GPU busy, budget) is not retried for a minute: memory lookups on
            # every turn would otherwise rescan /proc and nvidia-smi each time
            Hub.for_workspace(self.workspace).ensure(self.provider, retry_after=60)

    @property
    def dim(self) -> int:
        # opening the index reads dim: take it from the model's config in the HF cache rather
        # than starting the server (which can take minutes) while the memory service is locked
        if self._inner._dim is None:
            self._inner._dim = _hf_hidden_size(self.provider.model)
        if self._inner._dim is None:
            self._ready()
        return self._inner.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        self._ready()
        return self._inner.embed(texts)


def make_embedder(spec: str = "hash", workspace: str | None = None) -> Embedder:
    """Build an embedder from a spec string (see module docstring)."""
    spec = (spec or "hash").strip()
    kind, _, arg = spec.partition(":")
    if kind == "hash":
        return HashingEmbedder(int(arg) if arg else 512)
    if kind == "openai":
        endpoint, _, model = arg.partition("|")
        if not endpoint or not model:
            raise ValueError("openai embedder spec is 'openai:<endpoint>|<model>'")
        return OpenAIEmbedder(endpoint, model)
    if kind == "local":
        return LocalEmbedder(arg)
    if kind == "provider":
        if not arg or not workspace:
            raise ValueError("provider embedder spec is 'provider:<name>' (needs a workspace)")
        return ProviderEmbedder(arg, workspace)
    raise ValueError(f"unknown embedder spec {spec!r}")
