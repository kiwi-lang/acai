"""Self-improvement loop, offline first.

* :mod:`acai.improve.traces` — audit runs as normalised :class:`Trace` records.
* :mod:`acai.improve.score` — deterministic scores and per-(agent, model) summaries.

The loop itself is the ``self-improve`` blueprint (``load_traces`` →
``score_traces`` → …); reflection, patch proposals and the eval gate come next.
"""

from acai.improve.score import GroupSummary, Score, format_report, score_trace, summarize
from acai.improve.traces import Trace, iter_traces, load_trace

__all__ = ["GroupSummary", "Score", "Trace", "format_report", "iter_traces", "load_trace",
           "score_trace", "summarize"]
