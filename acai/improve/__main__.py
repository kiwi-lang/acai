"""``python -m acai.improve [--dir AUDIT_DIR] [--days N] [--agent A] [--json]``

Scores recent runs and prints the per-(agent, model) report.  The audit
directory defaults to ``$ACAI_WORKSPACE/.audit``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from acai.improve import format_report, iter_traces, score_trace, summarize


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m acai.improve", description=__doc__.splitlines()[0])
    ws = os.environ.get("ACAI_WORKSPACE", os.path.expanduser("~/.acai"))
    ap.add_argument("--dir", default=os.path.join(ws, ".audit"), help="audit directory")
    ap.add_argument("--days", type=float, default=0, help="only runs from the last N days (0 = all)")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--agent", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    since = time.time() - args.days * 86400 if args.days else None
    traces = list(iter_traces(args.dir, since=since, limit=args.limit,
                              agent=args.agent, model=args.model))
    scored = [(t, score_trace(t)) for t in traces]
    groups = summarize(scored)
    if args.json:
        print(json.dumps({"groups": [g.as_dict() for g in groups],
                          "runs": [{**s.as_dict(), "agent": t.agent, "model": t.model,
                                    "status": t.status} for t, s in scored]}, indent=2))
    else:
        print(f"audit dir: {args.dir}\n")
        print(format_report(groups, scored))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
