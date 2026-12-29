import time
from acai.utils import run_health as rh
from acai.provider.base import _parse_openai_sse, StreamDone, usage_of

def test_llm_call_and_report(tmp_path):
    rh.configure(str(tmp_path))
    run = {"run_id": "r1", "project": "p", "task_id": "t1", "agent": "coder"}
    rh.llm_call(run, prompt=1000, cached=None, reused=0, output=10)
    rh.llm_call(run, prompt=1200, cached=900, reused=1000, output=20)
    t = time.time()
    base = dict(queries=100, hits=90, prompt=100, generated=5, preemptions=0, requests=1,
                running=2, waiting=0, kv_usage=.5, kv_tokens=1000, model="m")
    rh.record_sample("http://x", base, ts=t - 120)
    rh.record_sample("http://x", {**base, "queries": 300, "hits": 90, "prompt": 300}, ts=t - 60)
    r = rh.report(hours=1)
    assert r["llm"]["calls"] == 2 and r["llm"]["prompt"] == 2200 and r["llm"]["known"] == 1
    run_row = [x for x in r["runs"] if x["run_id"] == "r1"][0]
    assert run_row["context_tokens"] == 1200 and run_row["reused_tokens"] == 1000
    sv = r["servers"][0]
    assert sv["kv_tokens"] == 1000 and sv["live_context"] == 1200
    assert sv["recent"]["hit_rate"] == 0.0 and sv["recent"]["queries"] == 200

def test_parse_metrics():
    text = ('# HELP x\nvllm:prefix_cache_hits_total{model_name="q",engine="0"} 5.0\n'
            'vllm:prefix_cache_queries_total{model_name="q",engine="0"} 10.0\n'
            'vllm:cache_config_info{block_size="16",num_gpu_blocks="4"} 1.0\n')
    m = rh.parse_vllm_metrics(text)
    assert m == {"hits": 5.0, "queries": 10.0, "kv_tokens": 64, "model": "q"}

class R:
    def __init__(self, lines): self.lines = lines
    def iter_lines(self, decode_unicode=True): return iter(self.lines)

def test_stream_usage():
    lines = ['data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}',
             'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":48}}}',
             'data: [DONE]']
    done = [e for e in _parse_openai_sse(R(lines)) if isinstance(e, StreamDone)][0]
    assert done.usage == {"prompt_tokens": 50, "completion_tokens": 2, "cached_tokens": 48}
    assert usage_of(None) == {}
