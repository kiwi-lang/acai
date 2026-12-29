.PHONY: doc build-doc serve-doc update-doc virtual-env install back-dev front-dev \
       build-ui build-wheel build clean tests test-all test-integration hello vllm vllm-qwen4

doc: build-doc

build-doc:
	sphinx-build -W --color -c docs/ -b html docs/ _build/html

serve-doc:
	sphinx-serve

update-doc: build-doc serve-doc

VENV ?= /opt/work/.venv

virtual-env:
	@[ -d $(VENV) ] || uv venv --python=3.12 --seed $(VENV)

install: virtual-env
	(. $(VENV)/bin/activate && pip install -r requirements.txt)
	(. $(VENV)/bin/activate && pip install -e '.[models]')

back-dev:
	(. $(VENV)/bin/activate && FLASK_STATIC=$(pwd) acai uber --debug 1 --extern_llm 1)

vllm:
	(. $(VENV)/bin/activate && FLASK_STATIC=$(pwd) acai serve --model "Qwen/Qwen3-Coder-Next-FP8")

# Qwen4-35B-A3B NVFP4 + MTP from the milabench homelab entry, sized to leave the Spark room for other work:
# 8 sequences, 16 GiB of KV (vLLM: 1.22M tokens; 24 GiB peaked at 34 % with 4 agents, 6 GiB thrashed the prefix cache)
# and per-call cached_tokens (the Run health page). Served by the vLLM nightly in
# QWEN4_VLLM (167 s start, ~68 GiB in all); QWEN4_VLLM= runs the entry's podman image instead (192 s, ~78 GiB).
# Both get a 65 GiB cap on host memory (systemd scope / podman --memory; GPU allocations are not charged to it)
# and memwatch, which watches the whole machine; see acai serve --help.
# The flags come from the machine profile (acai/machines/gb10.yaml: serve.<entry>.server_args); set
# QWEN4_ARGS to override them for one launch.
QWEN4_ARGS ?=
QWEN4_VLLM ?= /opt/acai/.venv-vllm035/bin/vllm

vllm-qwen4:
	(. $(VENV)/bin/activate && acai serve --milabench homelab-vllm-qwen4-35b-a3b-nvfp4-mtp \
		--server_args "$(QWEN4_ARGS)" $(if $(QWEN4_VLLM),--vllm_bin $(QWEN4_VLLM)))

vllm-small:
	(. $(VENV)/bin/activate && FLASK_STATIC=$(pwd) acai serve --model "google/gemma-4-31B-it")


front-dev:
	(cd acai/ui && npm i && npm run dev)

# -- Build targets -----------------------------------------------------------

build-ui:
	cd acai/ui && npm ci && VITE_API_URL= VITE_BASE_PATH=/ npx vite build --outDir dist

build-wheel: build-ui
	python -m build

build: build-wheel

clean:
	rm -rf acai/ui/dist dist build *.egg-info

# -- Tests -------------------------------------------------------------------

tests:
	$(eval _MOD := acai.$(subst /,.,$(basename $(FILE))))
	(. $(VENV)/bin/activate && python -m pytest tests/$(dir $(FILE))test_$(notdir $(FILE)) --cov=$(_MOD) --cov-report=term-missing -v)

test-all:
	(. $(VENV)/bin/activate && python -m pytest tests/ --cov=acai --cov-report=term-missing --cov-report=html -v \
		--cov-config=tox.ini)

test-integration:
	(. $(VENV)/bin/activate && python -m pytest tests/integrations/ -v -s \
		--timeout=120)

hello:
	@echo "hello world"
