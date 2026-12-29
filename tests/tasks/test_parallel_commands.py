"""acai.tasks.parallel: which commands may run together, and the serial-run nudge."""

from __future__ import annotations

import pytest

from acai.tasks.parallel import SerialRunNudge, command_writes, exec_kind


@pytest.mark.parametrize("cmd", [
    "./bin/sema_test 2>&1 | tail -20",
    "cd /w/x && ctest -j8 -R 'a|b' --output-on-failure",
    "./bin/lython rvm t.py > /tmp/out.txt 2>&1; diff /tmp/out.txt /tmp/exp.txt",
    "grep -rn foo src | head; cat a.txt >&2",
    "ls 2>/dev/null",
    "/opt/acai/workspace/tools/lython-build.sh \"$PWD\" vm_test 2>&1 | tail -20 && ./bin/vm_test",
    "git diff HEAD~1 && git log --oneline -3 && git status",
    "./x | tee /tmp/log.txt",
])
def test_read_only_commands(cmd):
    assert not command_writes(cmd)


@pytest.mark.parametrize("cmd", [
    "python3 - <<'EOF'\nopen('a','w')\nEOF",
    "cat > tests/x.cpp <<'EOF'\nint x;\nEOF",
    "sed -i 's/a/b/' src/x.cpp",
    "cp /tmp/bak src/x.cpp && ./bin/t",
    "./gen > src/generated.cpp",
    "echo x >> notes.txt",
    "git checkout -- src && ./t",
    "git -C repo commit -am x",
    "pip install foo",
    "python3 -c 'open(\"x\",\"w\")'",
    "pkill -f lython",
    "./x | tee out.log",
    "rm -rf build",
])
def test_writing_commands(cmd):
    assert command_writes(cmd)


def test_exec_kind():
    assert exec_kind("shell_bash", {"command": "./bin/t"}) == "run"
    assert exec_kind("shell_bash", {"command": "cmake --build build -j8"}) == "build"
    assert exec_kind("shell_bash", {"command": "cd b && make"}) == "build"
    assert exec_kind("shell_bash", {"command": "make_thing.sh"}) == "run"
    assert exec_kind("code_build", {}) == "build"
    assert exec_kind("code_run_tests", {"cwd": "."}) == "run"
    assert exec_kind("shell_bash", {"command": "sed -i x f"}) == ""
    assert exec_kind("shell_bash", {"command": ""}) == ""
    assert exec_kind("shell_run_script", {"script": "ls"}) == ""
    assert exec_kind("filesystem_edit_file", {"path": "x"}) == ""
    assert exec_kind("shell_bash", '{"command": "./t"}') == "run"


def test_nudge_after_a_streak_at_most_twice():
    n = SerialRunNudge(streak=3, max_notes=2)
    run = [("shell_bash", {"command": "./bin/sema_test"})]
    assert [bool(n.after_round(run)) for _ in range(3)] == [False, False, True]
    # an edit (or a round of several calls) breaks the streak
    assert not n.after_round(run)
    assert not n.after_round([("filesystem_edit_file", {"path": "a"})])
    assert not n.after_round(run) and not n.after_round(run)
    assert n.after_round(run)
    assert not any(n.after_round(run) for _ in range(6))  # max_notes reached


def test_nudge_ignores_reads_and_grouped_rounds():
    n = SerialRunNudge(streak=2)
    assert not n.after_round([("shell_bash", {"command": "grep -rn x src"})])
    assert not n.after_round([("shell_bash", {"command": "grep -rn y src"})])
    two = [("shell_bash", {"command": "./a_test"}), ("shell_bash", {"command": "./b_test"})]
    assert not n.after_round(two) and not n.after_round(two)
