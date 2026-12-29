"""edit_file and apply_patch: the misses the solver hit on lython, and what they return.

Each failed edit of the lython runs (2026-12-28) cost a re-read: the tool said
"old_string not found" and nothing else, or silently replaced the first of
several matches.
"""

from __future__ import annotations

import json

from acai.tools.filesystem import apply_patch, edit_file

CPP = '''TEST_CASE("SEMA_Module_Ownership") {
    Module* mod = nullptr;
    analyse_module(String("class Point:\\n"
                          "    pass\\n"),
                   mod);
    CHECK(mod != nullptr);{TRAIL}
}

int f(int x) {
    return x;
}

int g(int x) {
    return x;
}
'''.replace("{TRAIL}", "   ")


def _file(tmp_path, text=CPP, name="t.cpp"):
    p = tmp_path / name
    p.write_text(text)
    return p


def _edit(p, **kw):
    return json.loads(edit_file(str(p), **kw))


def test_exact_edit_shows_the_result(tmp_path):
    p = _file(tmp_path)
    r = _edit(p, old_string="int f(int x) {\n    return x;", new_string="int f(int x) {\n    return x + 1;")
    assert r["ok"] and "return x + 1;" in r["result"] and "10:" in r["result"]
    assert "return x + 1;" in p.read_text()


def test_several_matches_is_an_error_not_the_first(tmp_path):
    p = _file(tmp_path)
    r = _edit(p, old_string="    return x;", new_string="    return 0;")
    assert "2 places" in r["error"] and r["lines"] == [10, 14]
    assert p.read_text() == CPP


def test_miss_returns_the_closest_lines(tmp_path):
    p = _file(tmp_path)
    r = _edit(p, old_string="int f(int y) {\n    return x;\n}", new_string="int f(int y) {}")
    assert r["error"] == "old_string not found"
    assert "9: int f(int x) {" in r["closest_lines"]


def test_already_applied(tmp_path):
    p = _file(tmp_path)
    r = _edit(p, old_string="CHECK(mod == nullptr);", new_string="CHECK(mod != nullptr);")
    assert "already" in r["hint"]


def test_trailing_whitespace_tier(tmp_path):
    p = _file(tmp_path)
    r = _edit(p, old_string="    CHECK(mod != nullptr);\n}", new_string="    CHECK(mod);\n}")
    assert r["ok"] and "trailing whitespace" in r["note"]


def test_double_escaped_string_literal(tmp_path):
    """The model wrote \\\\n (escaped twice) where the C++ source has \\n."""
    p = _file(tmp_path)
    old = 'analyse_module(String("class Point:\\\\n"'
    r = _edit(p, old_string=old, new_string='analyse_module(String("class P:\\\\n"')
    assert r["ok"] and "escapes" in r["note"]
    assert 'String("class P:\\n"' in p.read_text()


def test_indentation_tier_reindents(tmp_path):
    p = _file(tmp_path)
    r = _edit(p, old_string="int g(int x) {\nreturn x;\n}", new_string="int g(int x) {\nreturn -x;\n}")
    assert r["ok"] and "indentation" in r["note"]
    assert "int g(int x) {\nreturn -x;" in p.read_text() or "    return -x;" in p.read_text()


def test_edits_are_all_or_nothing(tmp_path):
    p = _file(tmp_path)
    r = _edit(p, edits=[{"old_string": "int f(", "new_string": "int ff("},
                        {"old_string": "nope", "new_string": "x"}])
    assert r["edit"] == 1 and r["applied"].startswith("none")
    assert p.read_text() == CPP
    r = _edit(p, edits=[{"old_string": "int f(", "new_string": "int ff("},
                        {"old_string": "int g(", "new_string": "int gg("}])
    assert r["ok"] and r["replacements"] == 2
    assert "int ff(" in p.read_text() and "int gg(" in p.read_text()


def test_patch_updates_adds_deletes_and_moves(tmp_path):
    _file(tmp_path)
    _file(tmp_path, "old\n", "old.h")
    _file(tmp_path, "a\nb\nc\n", "m.txt")
    patch = """*** Begin Patch
*** Update File: t.cpp
@@ int g(int x) {
-    return x;
+    return -x;
*** Add File: new.h
+#pragma once
*** Delete File: old.h
*** Update File: m.txt
*** Move to: moved.txt
@@
 a
-b
+B
*** End Patch"""
    r = json.loads(apply_patch(patch, cwd=str(tmp_path)))
    assert r["ok"], r
    text = (tmp_path / "t.cpp").read_text()
    assert "int f(int x) {\n    return x;" in text and "int g(int x) {\n    return -x;" in text
    assert (tmp_path / "new.h").read_text() == "#pragma once\n"
    assert not (tmp_path / "old.h").exists() and not (tmp_path / "m.txt").exists()
    assert (tmp_path / "moved.txt").read_text() == "a\nB\nc\n"


def test_patch_that_does_not_apply_changes_nothing(tmp_path):
    p = _file(tmp_path)
    patch = """*** Begin Patch
*** Add File: new.h
+x
*** Update File: t.cpp
@@
-    return y;
+    return z;
*** End Patch"""
    r = json.loads(apply_patch(patch, cwd=str(tmp_path)))
    assert r["applied"] == "none" and "hunk 1" in r["error"]
    assert p.read_text() == CPP and not (tmp_path / "new.h").exists()


def test_patch_off_by_one_space_is_written_with_the_files_indentation(tmp_path):
    # the hunk's - and + lines carry one stray space each ("-     return x;"): the match
    # ignores indentation, and the added lines take the file's indentation, not the stray space
    p = _file(tmp_path, "int g(int x) {\n    if (x) {\n        return x;\n    }\n}\n", "g.cpp")
    patch = """*** Begin Patch
*** Update File: g.cpp
@@
-         return x;
+         int y = x + 1;
+         return y;
*** End Patch"""
    r = json.loads(apply_patch(patch, cwd=str(tmp_path)))
    assert r.get("ok"), r
    assert p.read_text() == ("int g(int x) {\n    if (x) {\n        int y = x + 1;\n"
                             "        return y;\n    }\n}\n")
