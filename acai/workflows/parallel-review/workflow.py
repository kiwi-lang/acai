"""Parallel review: three reviewers read the request at the same time, then a
summariser merges their notes.  The source of definition.json (see
``acai workflow import``)."""

from acai.tasks.dsl import Workflow

DESCRIPTION = (
    "Fork / join example: correctness, security and clarity reviewers run side by "
    "side (Parallel), then one agent merges their findings into the reply."
)

SECURITY_PROMPT_TEMPLATE = (
    "Find security problems in: {{context}}. List them tersely; say 'none' if none."
)

CLARITY_PROMPT_TEMPLATE = (
    "Point out unclear naming or structure in: {{context}}. Tersely; 'none' if none."
)

MERGE_PROMPT_TEMPLATE = """Three reviewers answered (correctness, security, clarity, in that order). Merge their findings into one short review:

{{context}}"""

wf = Workflow("parallel-review", name="Parallel Review", description=DESCRIPTION)

start = wf.start("start", preview_message="Review: def add(a, b): return a - b", pos=(0, 0))
turn = wf.append("turn", a=start.history, b=start.message, label="Turn", pos=(260, 0))
fork = wf.parallel("fork", branches=3, pos=(520, 0))
correctness = wf.simple_agent(
    "correctness",
    context=turn.result,
    agent="default",
    stream_mode="silent",
    prompt_template="Find correctness bugs in: {{context}}. List them tersely; say 'none' if none.",
    label="Correctness",
    pos=(780, -200),
)
security = wf.simple_agent(
    "security",
    context=turn.result,
    agent="default",
    stream_mode="silent",
    prompt_template=SECURITY_PROMPT_TEMPLATE,
    label="Security",
    pos=(780, 0),
)
clarity = wf.simple_agent(
    "clarity",
    context=turn.result,
    agent="default",
    stream_mode="silent",
    prompt_template=CLARITY_PROMPT_TEMPLATE,
    label="Clarity",
    pos=(780, 200),
)
notes1 = wf.append(
    "notes1",
    a=turn.result,
    b=correctness.response,
    label="+ correctness",
    pos=(1040, -100),
)
notes2 = wf.append(
    "notes2",
    a=notes1.result,
    b=security.response,
    label="+ security",
    pos=(1300, -100),
)
notes3 = wf.append(
    "notes3",
    a=notes2.result,
    b=clarity.response,
    label="+ clarity",
    pos=(1560, -100),
)
merge = wf.simple_agent(
    "merge",
    context=notes3.result,
    agent="default",
    prompt_template=MERGE_PROMPT_TEMPLATE,
    label="Merge",
    pos=(1820, 0),
)
end = wf.output("end", pos=(2080, 0))

start >> turn >> fork
fork.exec_branch_0 >> correctness
fork.exec_branch_1 >> security
fork.exec_branch_2 >> clarity
fork.exec_then >> notes1 >> notes2 >> notes3 >> merge >> end
