"""Brace scanner, code_show_symbol, file_outline line ranges, build / test diagnostics."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from acai.tools._lib import cscan, diagnostics as diag
from acai.tools.code import build, file_outline, run_tests, show_symbol

CPP = r'''
#include <vector>
#define MAX(a, b) ((a) > (b) ? (a) : (b)) { not code }
namespace lython {

// a comment with a brace {
struct Point { int x; int y; };

class Analyser : public Base<int> {
  public:
    int exec(int depth) const override {
        if (depth > 0) { return depth; }
        auto f = [&](int v) { return v + 1; };
        return f(depth);
    }
    void declared_only(int x);
    struct Inner { void go() {} };
};

int Analyser::declared_only_impl(int x) {
    const char* s = "not a } brace";
    char c = '}';
    std::vector<int> v = {1, 2, 3};
    for (int i : v) { x += i; }
    return x;
}

template <typename T>
T twice(T v) {
    return v * 2;
}

Analyser::Analyser(int a) : Base<int>(a), _a{a} {
}

bool operator==(Point const& a, Point const& b) { return a.x == b.x; }

}  // namespace lython
'''


def _flat(src):
    return {(s.kind, s.qualified): (s.line_start, s.line_end) for s in cscan.walk(cscan.scan(src))}


class TestScan:
    def test_symbols_and_ranges(self):
        syms = _flat(CPP)
        assert syms[("namespace", "lython")] == (4, CPP.count("\n"))
        assert ("struct", "lython::Point") in syms
        assert ("class", "lython::Analyser") in syms
        start, end = syms[("method", "lython::Analyser::exec")]
        lines = CPP.splitlines()
        assert "int exec(int depth)" in lines[start - 1]
        assert lines[end - 1].strip() == "}"
        assert ("method", "lython::Analyser::Inner::go") in syms
        a, b = syms[("function", "Analyser::declared_only_impl")]
        assert lines[b - 1].strip() == "}" and b - a == 6  # strings / chars / init lists ignored
        a, _ = syms[("function", "twice")] if ("function", "twice") in syms else syms[("function", "lython::twice")]
        assert lines[a - 1].startswith("template")

    def test_no_control_flow_or_lambdas(self):
        names = {q for _, q in _flat(CPP)}
        assert not any(n.endswith(("::if", "::for", "f")) and "twice" not in n and "f" == n[-1] for n in names)
        assert all("lambda" not in n for n in names)

    def test_constructor_with_init_list_and_operator(self):
        names = {q for _, q in _flat(CPP)}
        assert "Analyser::Analyser" in names
        assert any("operator==" in n for n in names)

    def test_class_with_base_has_a_clean_name(self):
        src = "struct SemanticAnalyser: public BaseVisitor<SemanticAnalyser, false, X> {\n int f() { return 1; }\n};\n"
        assert ("struct", "SemanticAnalyser") in _flat(src)
        assert ("method", "SemanticAnalyser::f") in _flat(src)

    def test_js_and_rust(self):
        js = "export class A {\n  run(x) {\n    if (x) { return 1 }\n  }\n}\nfunction main() {\n}\n"
        assert {("class", "A"), ("method", "A::run"), ("function", "main")} <= set(_flat(js))
        rs = "impl Foo for Bar {\n    fn go(&self) -> u32 {\n        1\n    }\n}\n"
        assert ("method", "Bar::go") in _flat(rs)

    def test_blank_keeps_lines(self):
        src = 'a /* x\ny */ b "s{" // c {\nR"(raw } )" d'
        out = cscan.blank(src)
        assert out.count("\n") == src.count("\n") and "{" not in out and "}" not in out


@pytest.fixture
def project(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "sema.cpp").write_text(CPP)
    (tmp_path / "src" / "sema.h").write_text(
        "namespace lython {\nclass Analyser {\n  int exec(int depth) const;\n  int x = exec(1);\n};\n}\n")
    (tmp_path / "tool.py").write_text("class Runner:\n    def exec(self):\n        return 1\n\n\ndef helper():\n    pass\n")
    return tmp_path


class TestShowSymbol:
    def test_qualified(self, project):
        r = json.loads(show_symbol("Analyser::exec", cwd=str(project)))
        assert r["count"] == 1
        m = r["matches"][0]
        assert m["path"] == "src/sema.cpp" and "int exec(int depth) const override" in m["source"]
        assert r["declarations"] == ["src/sema.h:3: int exec(int depth) const;"]

    def test_bare_name_finds_every_language(self, project):
        r = json.loads(show_symbol("exec", cwd=str(project)))
        assert {m["path"] for m in r["matches"]} == {"src/sema.cpp", "tool.py"}

    def test_dotted_python(self, project):
        r = json.loads(show_symbol("Runner.exec", cwd=str(project), path="tool.py"))
        assert r["matches"][0]["line_start"] == 2 and "return 1" in r["matches"][0]["source"]

    def test_suggestions(self, project):
        r = json.loads(show_symbol("helpr", cwd=str(project)))
        assert r["count"] == 0 and "helper" in r["suggestions"]

    def test_bad_input(self, project):
        assert "error" in json.loads(show_symbol("a b", cwd=str(project)))
        assert "error" in json.loads(show_symbol("x", cwd=str(project), path="nope"))

    def test_long_symbols_are_cut(self, project):
        body = "\n".join(f"    x += {i};" for i in range(400))
        (project / "big.cpp").write_text(f"int big(int x) {{\n{body}\n    return x;\n}}\n")
        m = json.loads(show_symbol("big", cwd=str(project)))["matches"][0]
        assert m["line_end"] == 403 and "first 250 shown" in m["note"]


def test_outline_has_real_ranges(project):
    r = json.loads(file_outline(str(project / "src" / "sema.cpp")))
    ns = r["symbols"][0]
    assert ns["type"] == "namespace" and ns["line_end"] > ns["line_start"] + 30
    cls = next(s for s in ns["members"] if s["name"] == "Analyser")
    assert any(m["name"] == "exec" and m["line_end"] > m["line_start"] for m in cls["members"])


GCC_OUT = """\
[1/3] Building CXX object a.o
FAILED: CMakeFiles/lib.dir/src/a.cpp.o
/w/src/a.cpp: In function 'int f(S)':
/w/src/a.cpp:3:23: error: 'struct S' has no member named 'y'
    3 | int f(S s) { return s.y; }
      |                       ^
/w/src/a.h:9:5: note: declared here
/w/src/a.cpp:7:1: warning: unused variable 'z' [-Wunused-variable]
FAILED: CMakeFiles/lib.dir/src/b.cpp.o
/w/src/a.cpp:3:23: error: 'struct S' has no member named 'y'
    3 | int f(S s) { return s.y; }
/usr/bin/ld: lib.a(c.o): in function `g()': undefined reference to `h()'
collect2: error: ld returned 1 exit status
ninja: build stopped: subcommand failed.
"""


class TestDiagnostics:
    def test_compiler_errors(self):
        r = diag.compiler_errors(GCC_OUT, cwd="/w")
        assert r["error_count"] == 1  # the header's error seen from two TUs counts once
        e = r["errors"][0]
        assert (e["file"], e["line"], e["col"]) == ("src/a.cpp", 3, 23)
        assert e["context"][0].strip().startswith("3 |") and e["notes"] == ["src/a.h:9: declared here"]
        assert r["warning_count"] == 1
        assert r["failed_targets"] == ["CMakeFiles/lib.dir/src/a.cpp.o", "CMakeFiles/lib.dir/src/b.cpp.o"]
        assert any("undefined reference to `h()'" in x for x in r["link_errors"])

    def test_ctest(self):
        out = ("50% tests passed, 2 tests failed out of 4\n\nThe following tests FAILED:\n"
               "\t  3 - parser crash (SEGFAULT)\n\t  4 - sema, names (Failed)\nErrors while running CTest\n")
        assert diag.ctest_failures(out) == [{"name": "parser crash", "why": "SEGFAULT"},
                                            {"name": "sema, names", "why": "Failed"}]
        assert diag.crash_signal(8, out) == "SIGSEGV"
        assert diag.crash_signal(-6, "") == "SIGABRT"
        assert diag.crash_signal(139, "") == "SIGSEGV"
        assert diag.crash_signal(1, "assert failed") == ""

    def test_single_command(self):
        assert diag.single_command("ASAN=1 ./bin/t --x 'a b'") == ["./bin/t", "--x", "a b"]
        assert diag.single_command("make && ./t") is None


def test_build_reports_every_error(tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        from acai.tools._lib import proc as _proc
        mp.setattr(_proc, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, GCC_OUT, ""))
        r = json.loads(build(cwd="/w", command="ninja"))
    assert r["passed"] is False and r["errors"][0]["file"] == "src/a.cpp"
    assert len(r["stdout"]) <= 1200


needs_gcc = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("gdb")), reason="needs g++ and gdb")


@needs_gcc
def test_crash_gets_a_backtrace(tmp_path):
    (tmp_path / "c.cpp").write_text(
        "struct N { N* next; int v; };\nint walk(N* n) { return n->next->v; }\n"
        "int main() { N a{nullptr, 1}; return walk(&a); }\n")
    subprocess.run(["g++", "-g", "-O0", "-o", "crash", "c.cpp"], cwd=tmp_path, check=True)
    r = json.loads(run_tests(cwd=str(tmp_path), command="./crash"))
    if "backtrace_error" in r:
        pytest.skip(f"gdb cannot run here: {r['backtrace_error']}")
    assert r["crash"] == "SIGSEGV"
    assert r["backtrace"][0].startswith("#0 walk") and r["backtrace"][0].endswith("c.cpp:2")


def test_search_takes_context_lines_and_path(tmp_path):
    import json as _json
    from acai.tools import code as _code
    (tmp_path / "a.txt").write_text("one\ntwo\nthree\nfour\n")
    (tmp_path / "b.txt").write_text("two\n")
    r = _json.loads(_code.search(pattern="three", cwd=str(tmp_path),
                                 path=str(tmp_path / "a.txt"), context_lines=1))
    assert any("two" in m for m in r["matches"]) and any("four" in m for m in r["matches"])
    r = _json.loads(_code.search(pattern="two", cwd=str(tmp_path), path="b.txt"))
    assert r["count"] == 1
