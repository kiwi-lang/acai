"""Parallel review: three reviewers read the request at the same time, then a
summariser merges their notes.  The source of definition.json (see
``acai workflow import``)."""
from acai.tasks.dsl import Workflow

wf = Workflow(
    "parallel-review",
    name="Parallel Review",
    description=("Fork / join example: correctness, security and clarity reviewers run side by "
                 "side (Parallel), then one agent merges their findings into the reply."),
)

start = wf.start("start", label="Start", preview_message="Review: def add(a, b): return a - b",
                 pos=(0, 0))
turn = wf.append("turn", label="Turn", a=start.history, b=start.message, pos=(260, 0))
fork = wf.parallel("fork", label="Parallel", branches=3, pos=(520, 0))

REVIEWERS = {
    "correctness": "Find correctness bugs in: {{context}}. List them tersely; say 'none' if none.",
    "security": "Find security problems in: {{context}}. List them tersely; say 'none' if none.",
    "clarity": "Point out unclear naming or structure in: {{context}}. Tersely; 'none' if none.",
}
corr = wf.simple_agent("correctness", label="Correctness", agent="default", stream_mode="silent",
                       prompt_template=REVIEWERS["correctness"], context=turn.result,
                       pos=(780, -200))
sec = wf.simple_agent("security", label="Security", agent="default", stream_mode="silent",
                      prompt_template=REVIEWERS["security"], context=turn.result, pos=(780, 0))
clar = wf.simple_agent("clarity", label="Clarity", agent="default", stream_mode="silent",
                       prompt_template=REVIEWERS["clarity"], context=turn.result, pos=(780, 200))

notes1 = wf.append("notes1", label="+ correctness", a=turn.result, b=corr.response, pos=(1040, -100))
notes2 = wf.append("notes2", label="+ security", a=notes1.result, b=sec.response, pos=(1300, -100))
notes3 = wf.append("notes3", label="+ clarity", a=notes2.result, b=clar.response, pos=(1560, -100))
merge = wf.simple_agent(
    "merge", label="Merge", agent="default",
    prompt_template=("Three reviewers answered (correctness, security, clarity, in that order). "
                     "Merge their findings into one short review:\n\n{{context}}"),
    context=notes3.result, pos=(1820, 0))
end = wf.output("end", label="Output", pos=(2080, 0))

start >> turn >> fork
fork.exec_branch_0 >> corr
fork.exec_branch_1 >> sec
fork.exec_branch_2 >> clar
fork.exec_then >> notes1 >> notes2 >> notes3 >> merge >> end
