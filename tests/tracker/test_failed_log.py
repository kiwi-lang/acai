"""forge.failed_log: the CI excerpt a solver gets when its PR goes red."""
from acai.tracker import forge

WASM_API_LOG = """\
2026-12-29T23:34:21.9Z In file included from /emsdk/include/c++/v1/system_error:150:
2026-12-29T23:35:01.0Z [70/127] Building CXX object src/printer/error_printer.cpp.o
2026-12-29T23:37:40.0Z 2/7 Test #2: wasm_deep_nesting ................   Passed    2.57 sec
2026-12-29T23:37:41.0Z     Start 3: wasm_api
2026-12-29T23:37:42.0Z 3/7 Test #3: wasm_api .........................***Failed    0.47 sec
2026-12-29T23:37:42.1Z FAILED: api_input_no_jspi_no_capability
2026-12-29T23:37:42.2Z {"ok":false,"error":"EOFError: EOF when reading a line"}
2026-12-29T23:37:52.9Z The following tests FAILED:
2026-12-29T23:37:52.9Z \t  3 - wasm_api (Failed)
2026-12-29T23:37:52.9Z ##[error]Process completed with exit code 8.
2026-12-29T23:37:53.0Z Post job cleanup.
2026-12-29T23:37:53.1Z Cleaning up orphan processes
"""

ASAN_LOG = "\n".join(
    ["job\tstep\t2026-12-29T23:00:00.0Z [E] stdout src/sema/sema.cpp:3492 name - NameError: name 'x'"] * 200
    + ["job\tstep\t2026-12-29T23:00:01.0Z ==1==ERROR: LeakSanitizer: detected memory leaks",
       "job\tstep\t2026-12-29T23:00:01.0Z Direct leak of 64 byte(s) in 1 object(s) allocated from:",
       "job\tstep\t2026-12-29T23:00:01.0Z     #0 0x1 in malloc",
       "job\tstep\t2026-12-29T23:00:01.0Z     #1 0x2 in lython::ClassDef::inherit nodes.h:1060",
       "job\tstep\t2026-12-29T23:00:02.0Z SUMMARY: AddressSanitizer: 64 byte(s) leaked in 1 allocation(s).",
       "job\tstep\t2026-12-29T23:00:03.0Z ##[error]Process completed with exit code 8."])


def fake_run(outputs):
    calls = []

    def run(args, cwd, timeout=120, check=True):
        calls.append(args)
        return outputs.get(args[1], "")
    return run, calls


def test_reusable_workflow_job_falls_back_to_the_api(monkeypatch):
    # gh run view --log-failed prints nothing for "build / build-wasm"
    run, calls = fake_run({"run": "", "api": WASM_API_LOG})
    monkeypatch.setattr(forge, "_run", run)
    out = forge.failed_log("/repo", "https://github.com/o/r/actions/runs/1/job/42")
    head, tail = out.split("-- end of the log --")
    assert calls[1][:2] == ["gh", "api"] and calls[1][2].endswith("/actions/jobs/42/logs")
    assert "***Failed" in head and "FAILED: api_input_no_jspi_no_capability" in head
    assert "EOFError" in head                          # the line after a FAILED: line
    assert "system_error" not in head and "[70/127]" not in head and "Passed" not in head
    assert tail.rstrip().endswith("##[error]Process completed with exit code 8.")
    assert "orphan" not in tail                        # the tail ends at the last ##[error]


def test_sanitizer_report_beats_program_log_lines(monkeypatch):
    run, _ = fake_run({"run": ASAN_LOG})
    monkeypatch.setattr(forge, "_run", run)
    head = forge.failed_log("/repo", "x/job/7").split("-- end of the log --")[0]
    assert "LeakSanitizer" in head and "ClassDef::inherit" in head and "SUMMARY" in head
    assert "NameError" not in head


def test_unreadable_log_says_so(monkeypatch):
    run, _ = fake_run({})
    monkeypatch.setattr(forge, "_run", run)
    assert forge.failed_log("/repo", "x/job/7") == "(the job log could not be read)"
    assert forge.failed_log("/repo", "no job here") == ""
