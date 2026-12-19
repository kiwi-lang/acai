"""Names for workflows written in code form (see :mod:`acai.tasks.flow_dsl`).

``from acai.tasks.flow import *`` makes ``workflow``, ``loop``, ``each``,
``check``, ``collect`` and every node type (``agent_loop``, ``append``,
``output`` ...) known to editors and linters.  The file is never run: it is
compiled to a graph (``acai workflow import --file f.py``, the editor's
Python panel, ``POST /workflows/dsl/to-graph``).
"""

from __future__ import annotations

from typing import Any

from acai.tasks import nodes as _registry

_MSG = ("workflow code is compiled, not run: use `acai workflow import --file <file>` "
        "or acai.tasks.flow_dsl.compile_code(source)")


def _stub(name: str):
    def f(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"{name}(): {_MSG}")
    f.__name__ = name
    return f


workflow = _stub("workflow")
loop = _stub("loop")
each = _stub("each")
check = _stub("check")
collect = _stub("collect")
variable = _stub("variable")


def _node_types() -> list[str]:
    import acai.tasks.dynamic  # noqa: F401  (registers the flow nodes)
    return sorted(t for t in _registry._REGISTRY if t.isidentifier())


def __getattr__(name: str) -> Any:
    if name in _node_types():
        return _stub(name)
    raise AttributeError(name)


__all__ = ["workflow", "loop", "each", "check", "collect", "variable", *_node_types()]
