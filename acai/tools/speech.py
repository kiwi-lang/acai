"""Speech tools: read text aloud with the workspace's TTS provider (vLLM-Omni)."""

from __future__ import annotations

import json
import logging

from acai.orchestrator.context import current_client
from acai.orchestrator.tools import tool

log = logging.getLogger(__name__)


@tool(permissions=("write",), resources=("media:write",))
def synthesize(text: str, voice: str = "", language: str = "", provider: str = "") -> str:
    """Turn text into speech and save it as a WAV file.

    The first call may take a few minutes while the voice model loads.

    Args:
        text: What to say.
        voice: Voice name, when the model has several (empty = its default).
        language: Language hint such as "English" or "French" (empty = auto).
        provider: TTS provider name (empty = the first TTS provider).
    """
    client = current_client()
    if client is None:
        return json.dumps({"error": "no orchestrator client in worker context"})
    try:
        res = client.post("/hub/speech", {"text": text, "voice": voice, "language": language,
                                          "provider": provider}, timeout=1800)
    except Exception as exc:
        log.exception("speech.synthesize failed")
        return json.dumps({"error": str(exc)})
    if "error" in res:
        return json.dumps({"error": res["error"]})
    return json.dumps({k: res.get(k) for k in ("path", "url", "model", "seconds")})
