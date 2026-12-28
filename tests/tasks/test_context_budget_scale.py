"""The tool loop's context budget: the server's real counts correct the estimate."""

from acai.tasks.graph import _estimate_tokens, context_overflow, enforce_context_limit

VLLM = ("Failed: 400 — This model's maximum context length is 262144 tokens. However, your "
        "prompt contains 262450 input tokens, which exceeds this limit even without any "
        "output tokens. Please reduce the length of the input prompt.")


def test_context_overflow_parses_vllm_error():
    assert context_overflow({"event_type": "error", "data": {"message": VLLM}}) == (262144, 262450)
    assert context_overflow({"event_type": "error", "data": {"message": "Failed: 502"}}) is None
    assert context_overflow({"event_type": "error", "data": None}) is None


def test_scale_shrinks_the_budget():
    msgs = [{"role": "system", "content": "s"}] + [
        {"role": "user" if i % 2 else "assistant", "content": "x" * 3200} for i in range(40)]
    window, out = 20000, 1000
    plain, cut_plain = enforce_context_limit(msgs, window, out, keep_recent=12)
    scaled, cut_scaled = enforce_context_limit(msgs, window, out, keep_recent=12, scale=1.5)
    assert cut_plain and cut_scaled
    budget = (window - out) * 0.85
    assert _estimate_tokens(plain) <= budget
    assert _estimate_tokens(scaled) <= budget / 1.5 < _estimate_tokens(plain)
