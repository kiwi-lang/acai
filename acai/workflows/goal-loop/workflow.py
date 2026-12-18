"""Goal loop: work on the request, let a judge check it, repeat until done.

The source of definition.json, in code form (see acai.tasks.flow_dsl).
Regenerate the graph with ``acai workflow import --file workflow.py --id goal-loop``;
``acai workflow export --id goal-loop`` writes a graph edited in the UI back as code.
"""
from acai.tasks.flow import *

JUDGE = """You check whether an assistant finished what the user asked. Conversation:

{{context}}

Judge only the user's request as written: ignore improvements, extra analysis or anything \
the user did not ask for. If the last assistant reply answers the request, answer DONE. \
Only if a part of the request is missing or wrong, answer CONTINUE: <that missing part, as \
one short instruction>. Reply with that one line only."""


@workflow("goal-loop", name="Goal Loop", start={"label": "Start", "max_steps": 200})
def goal_loop(start):
    """Agent + Tools works on the request; a judge reads the transcript and answers DONE or CONTINUE with what is missing; the loop goes on (at most 3 rounds) until the judge is satisfied."""
    turn = append(a=start.history, b=start.message, label="Turn")
    history = turn.result
    for rounds in loop(history, max_iterations=3, label="Rounds (at most 3)"):
        work = agent_loop(history=history, agent=start.agent, persist=True,
                          label="Work (Agent + Tools)")
        judge = simple_agent(context=work.messages, agent="default", stream_mode="silent",
                             prompt_template=JUDGE, label="Judge")
        if "DONE" in judge.text[:40]:
            break
        # not done: the judge's note becomes the next user turn
        feedback = append(a=work.messages, b=judge.text, role="user", label="Judge feedback")
        history = feedback.result
    end = output(label="Output")
