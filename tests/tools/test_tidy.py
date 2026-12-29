"""The file tools' clean-ups: a stray one-space indent is removed from new code,
and clang-format (opt-in, ACAI_CLANG_FORMAT) formats the edited lines."""

from __future__ import annotations

import json
import os
import shutil

import pytest

from acai.tools._lib import tidy
from acai.tools.filesystem import apply_patch, edit_file, write_file

CF = os.environ.get("ACAI_TEST_CLANG_FORMAT") or "/opt/acai/workspace/tools/bin/clang-format"
if not os.path.isfile(CF):
    CF = shutil.which("clang-format") or ""
STYLE = "BasedOnStyle: LLVM\nIndentWidth: 4\nColumnLimit: 100\n"


def test_stray_space_rule():
    assert tidy.strip_stray_space(" class A {\n  int x;\n * c\n") == ("class A {\n  int x;\n * c\n", 1)
    assert tidy.fixes_stray_space("a.cpp", "int x;\n    y;\n")
    assert not tidy.fixes_stray_space("a.cpp", "int x;\n odd;\n")      # the file uses it
    assert not tidy.fixes_stray_space("a.md", "")                       # not code


def test_edit_removes_a_stray_space(tmp_path, monkeypatch):
    monkeypatch.delenv(tidy.ENV, raising=False)
    p = tmp_path / "t.cpp"
    p.write_text("// a\nint f();\n")
    r = json.loads(edit_file(str(p), old_string="int f();",
                             new_string="// doc\n class A {\n    int x;\n};\nint f();"))
    assert r["ok"] and "stray" in r["note"]
    assert p.read_text() == "// a\n// doc\nclass A {\n    int x;\n};\nint f();\n"


def test_patch_and_write_remove_a_stray_space(tmp_path, monkeypatch):
    monkeypatch.delenv(tidy.ENV, raising=False)
    p = tmp_path / "a.py"
    p.write_text("x = 1\n")
    r = json.loads(apply_patch("*** Begin Patch\n*** Update File: a.py\n@@\n x = 1\n+ y = 2\n"
                               "*** Add File: b.py\n+ z = 3\n*** End Patch", cwd=str(tmp_path)))
    assert r["ok"] and "stray" in r["note"]
    assert p.read_text() == "x = 1\ny = 2\n" and (tmp_path / "b.py").read_text() == "z = 3\n"
    r = json.loads(write_file(str(tmp_path / "c.cpp"), " int a;\n"))
    assert "stray" in r["note"] and (tmp_path / "c.cpp").read_text() == "int a;\n"


def test_no_clang_format_unless_asked(tmp_path, monkeypatch):
    monkeypatch.delenv(tidy.ENV, raising=False)
    (tmp_path / ".clang-format").write_text(STYLE)
    p = tmp_path / "t.cpp"
    r = json.loads(write_file(str(p), "int  f( int x ){return x;}\n"))
    assert "note" not in r and p.read_text() == "int  f( int x ){return x;}\n"


@pytest.mark.skipif(not CF, reason="no clang-format binary")
def test_clang_format_formats_only_the_edited_lines(tmp_path, monkeypatch):
    monkeypatch.setenv(tidy.ENV, CF)
    (tmp_path / ".clang-format").write_text(STYLE)
    p = tmp_path / "t.cpp"
    p.write_text("int  keep( int x ){return x;}\n\nint g() {\n    return 1;\n}\n")
    r = json.loads(edit_file(str(p), old_string="    return 1;", new_string="    int  y=2;\n    return y ;"))
    assert "clang-format" in r["note"]
    # the edited lines are formatted, the untouched line keeps its style
    assert p.read_text() == "int  keep( int x ){return x;}\n\nint g() {\n    int y = 2;\n    return y;\n}\n"
    r = json.loads(apply_patch("*** Begin Patch\n*** Add File: n.h\n+int  h( );\n*** End Patch",
                               cwd=str(tmp_path)))
    assert "clang-format" in r["note"] and (tmp_path / "n.h").read_text() == "int h();\n"


@pytest.mark.skipif(not CF, reason="no clang-format binary")
def test_clang_format_leaves_a_repo_without_config_alone(tmp_path, monkeypatch):
    monkeypatch.setenv(tidy.ENV, CF)
    p = tmp_path / "t.cpp"
    r = json.loads(write_file(str(p), "int  f( );\n"))
    assert "note" not in r and p.read_text() == "int  f( );\n"
