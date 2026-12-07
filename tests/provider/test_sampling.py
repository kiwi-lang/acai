"""Model options (sampling / grammar / LoRA): filtering, merging and per-backend mapping."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from acai.provider import sampling
from acai.provider.sampling import (
    UnsupportedOption,
    apply_sampling,
    filter_sampling,
    grammar_text,
    llamacpp_lora_ids,
    lora_launch_args,
    merge_sampling,
    normalize_lora,
)


class TestFilterAndMerge:
    def test_unknown_and_empty_keys_dropped(self):
        assert filter_sampling({"temperature": 0.2, "bogus": 1, "top_p": None, "seed": ""}) == {
            "temperature": 0.2}

    def test_numbers_coerced(self):
        out = filter_sampling({"temperature": "0.5", "top_k": "40", "max_tokens": 128.0})
        assert out == {"temperature": 0.5, "top_k": 40, "max_tokens": 128}

    def test_bad_number_ignored(self):
        assert filter_sampling({"temperature": "hot"}) == {}

    def test_reasoning_effort_validated(self):
        assert filter_sampling({"reasoning_effort": "HIGH"}) == {"reasoning_effort": "high"}
        assert filter_sampling({"reasoning_effort": "max"}) == {}

    def test_lora_normalized_and_empty_dropped(self):
        assert filter_sampling({"lora": "coder"}) == {"lora": [{"name": "coder", "scale": 1.0}]}
        assert filter_sampling({"lora": []}) == {}

    def test_merge_later_wins(self):
        assert merge_sampling({"temperature": 1, "top_p": 0.9}, None, {"temperature": 0.1}) == {
            "temperature": 0.1, "top_p": 0.9}

    def test_none_input(self):
        assert filter_sampling(None) == {}


class TestNormalizeLora:
    def test_forms(self):
        assert normalize_lora(None) == []
        assert normalize_lora("a") == [{"name": "a", "scale": 1.0}]
        assert normalize_lora({"name": "b", "scale": "0.5"}) == [{"name": "b", "scale": 0.5}]
        assert normalize_lora([{"name": "c", "scale": "x"}, {"scale": 1}, 3, ""]) == [
            {"name": "c", "scale": 1.0}]


class TestGrammarText:
    def test_root_kept(self):
        assert grammar_text('root ::= "a"') == 'root ::= "a"'
        assert grammar_text('root ::= "a"', "root") == 'root ::= "a"'

    def test_other_start_rule(self):
        assert grammar_text('answer ::= "y"', "answer") == 'root ::= answer\nanswer ::= "y"'


class TestApplyVLLM:
    def test_standard_and_vllm_keys(self):
        p = apply_sampling({}, {"temperature": 0.3, "top_p": 0.8, "top_k": 20, "min_p": 0.05,
                                "max_tokens": 64, "seed": 7, "stop": ["x"],
                                "repeat_penalty": 1.1, "reasoning_effort": "low",
                                "presence_penalty": 0.1, "frequency_penalty": 0.2},
                           backend="vllm")
        assert p == {"temperature": 0.3, "top_p": 0.8, "top_k": 20, "min_p": 0.05,
                     "max_tokens": 64, "seed": 7, "stop": ["x"], "repetition_penalty": 1.1,
                     "reasoning_effort": "low", "presence_penalty": 0.1,
                     "frequency_penalty": 0.2}

    def test_grammar_structured_outputs(self):
        p = apply_sampling({}, {"grammar": 'x ::= "1"', "grammar_root": "x"}, backend="vllm")
        assert p["structured_outputs"] == {"grammar": 'root ::= x\nx ::= "1"'}

    def test_grammar_with_tools_warns(self, caplog):
        with caplog.at_level("WARNING"):
            apply_sampling({"tools": [{}]}, {"grammar": 'root ::= "a"'}, backend="vllm")
        assert "tool calls" in caplog.text

    def test_lora_selects_model(self, caplog):
        p = apply_sampling({"model": "base"}, {"lora": [{"name": "a", "scale": 0.5},
                                                        {"name": "b"}]}, backend="vllm")
        assert p["model"] == "a"
        assert "one adapter" in caplog.text and "scale" in caplog.text

    def test_empty_sampling_is_noop(self):
        p = {"model": "m"}
        assert apply_sampling(p, {}, backend="vllm") is p and p == {"model": "m"}


class TestApplyLlamaCpp:
    def test_repeat_penalty_name_and_grammar(self):
        p = apply_sampling({}, {"repeat_penalty": 1.2, "grammar": 'root ::= "y"'},
                           backend="llamacpp")
        assert p == {"repeat_penalty": 1.2, "grammar": 'root ::= "y"'}

    def test_lora_ids(self):
        p = apply_sampling({}, {"lora": [{"name": "coder", "scale": 0.7}]}, backend="llamacpp",
                           lora_ids={"coder": 3})
        assert p["lora"] == [{"id": 3, "scale": 0.7}]

    def test_lora_not_loaded(self):
        with pytest.raises(UnsupportedOption, match="not loaded"):
            apply_sampling({}, {"lora": "writer"}, backend="llamacpp",
                           lora_ids={"coder": 0, "/x/coder.gguf": 0})

    def test_lora_ids_fetched_from_server(self):
        sampling._LORA_IDS.clear()
        resp = MagicMock()
        resp.json.return_value = [{"id": 0, "path": "/m/coder.gguf"}, {"id": 1, "path": "w.gguf"}]
        with patch("requests.get", return_value=resp) as get:
            p = apply_sampling({}, {"lora": "w"}, backend="llamacpp", endpoint="http://h:1")
            # cached: a second request does not call the server again
            llamacpp_lora_ids("http://h:1")
        assert p["lora"] == [{"id": 1, "scale": 1.0}]
        assert get.call_count == 1
        assert llamacpp_lora_ids("http://h:1")["/m/coder.gguf"] == 0

    def test_lora_listing_failure_gives_clear_error(self):
        sampling._LORA_IDS.clear()
        with patch("requests.get", side_effect=OSError("down")):
            with pytest.raises(UnsupportedOption, match="none"):
                apply_sampling({}, {"lora": "x"}, backend="llamacpp", endpoint="http://dead:1")
        sampling._LORA_IDS.clear()


class TestApplyOpenAI:
    def test_max_completion_tokens_and_dropped(self, caplog):
        with caplog.at_level("INFO"):
            p = apply_sampling({}, {"max_tokens": 10, "top_k": 5, "temperature": 0.0},
                               backend="openai")
        assert p == {"max_completion_tokens": 10, "temperature": 0.0}
        assert "top_k" in caplog.text

    def test_grammar_and_lora_refused(self):
        with pytest.raises(UnsupportedOption):
            apply_sampling({}, {"grammar": "root ::= x"}, backend="openai")
        with pytest.raises(UnsupportedOption):
            apply_sampling({}, {"lora": "a"}, backend="openai")


class TestLaunchArgs:
    def test_llamacpp(self):
        assert lora_launch_args("llamacpp", [{"path": "/a.gguf"}, {"name": "x"}]) == (
            "--lora /a.gguf --lora-init-without-apply")

    def test_vllm(self):
        out = lora_launch_args("vllm", [{"name": "c", "path": "/l/c"}, {"path": "/l/w"}],
                               max_rank=64)
        assert out == "--enable-lora --max-loras 2 --lora-modules c=/l/c w=/l/w --max-lora-rank 64"

    def test_none(self):
        assert lora_launch_args("vllm", []) == ""
        assert lora_launch_args("openai", [{"path": "/x"}]) == ""


class TestProviderConfigLoras:
    def test_from_dict_and_default_template(self):
        from acai.provider.config import ProviderConfig

        cfg = ProviderConfig.from_dict({
            "name": "l", "backend": "llamacpp", "models": [{"name": "/m.gguf", "slug": "m"}],
            "loras": [{"name": "coder", "path": "/coder.gguf"}, "bad"], "lora_max_rank": 8,
        })
        assert cfg.loras == [{"name": "coder", "path": "/coder.gguf"}]
        assert cfg.lora_max_rank == 8
        assert cfg.build_command().endswith("--lora /coder.gguf --lora-init-without-apply")

    def test_custom_template_uses_placeholder(self):
        from acai.provider.config import ProviderConfig

        cfg = ProviderConfig.from_dict({
            "name": "v", "backend": "vllm", "models": [{"name": "org/m", "slug": "m"}],
            "launch_template": "vllm serve {model} {lora_args}",
            "loras": [{"name": "a", "path": "/a"}],
        })
        assert cfg.build_command() == "vllm serve org/m --enable-lora --max-loras 1 --lora-modules a=/a"

    def test_no_loras_unchanged(self):
        from acai.provider.config import ProviderConfig

        cfg = ProviderConfig.from_dict({"name": "l", "backend": "llamacpp",
                                        "models": [{"name": "/m.gguf"}]})
        assert "--lora" not in cfg.build_command()


class TestAdapters:
    def _cfg(self, backend):
        from acai.provider.config import ModelConfig, ProviderConfig

        return ProviderConfig(name="p", backend=backend, endpoint="http://h:1",
                              models=[ModelConfig(name="m", slug="m")])

    def test_vllm_adapter_applies_sampling(self):
        from acai.provider.vllm import VLLMAdapter

        a = VLLMAdapter(self._cfg("llamacpp"))
        p = a._payload([{"role": "user", "content": "hi"}],
                       sampling={"temperature": 0.1, "grammar": 'root ::= "a"'})
        assert p["temperature"] == 0.1 and p["grammar"] == 'root ::= "a"'

    def test_vllm_adapter_without_sampling(self):
        from acai.provider.vllm import VLLMAdapter

        p = VLLMAdapter(self._cfg("vllm"))._payload([{"role": "user", "content": "hi"}])
        assert "grammar" not in p and "structured_outputs" not in p

    def test_openai_adapter_applies_sampling(self):
        from acai.provider.openai import OpenAIAdapter

        p = OpenAIAdapter(self._cfg("openai"))._payload(
            [{"role": "user", "content": "hi"}], sampling={"max_tokens": 9, "seed": 1})
        assert p["max_completion_tokens"] == 9 and p["seed"] == 1

    def test_anthropic_adapter_maps_and_refuses(self):
        from acai.provider.anthropic import AnthropicAdapter

        a = AnthropicAdapter(self._cfg("anthropic"))
        p = a._payload([{"role": "user", "content": "hi"}],
                       sampling={"top_k": 3, "max_tokens": 20, "stop": "END"})
        assert p["top_k"] == 3 and p["max_tokens"] == 20 and p["stop_sequences"] == ["END"]
        p = a._payload([{"role": "user", "content": "hi"}], sampling={"stop": ["A", "B"]})
        assert p["stop_sequences"] == ["A", "B"]
        with pytest.raises(UnsupportedOption):
            a._payload([{"role": "user", "content": "hi"}], sampling={"grammar": "root ::= x"})
        with pytest.raises(UnsupportedOption):
            a._payload([{"role": "user", "content": "hi"}], sampling={"lora": "x"})
