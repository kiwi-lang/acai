"""Goal loop: work on the request, let a judge check it, repeat until done.

The source of definition.json, in code form (see acai.tasks.flow_dsl).
Regenerate the graph with ``acai workflow import --file workflow.py --id goal-loop``;
``acai workflow export --id goal-loop`` writes a graph edited in the UI back as code.
"""

from acai.tasks.flow import agent_loop, append, loop, output, simple_agent, workflow

JUDGE = """You check whether an assistant finished what the user asked. Conversation:

{{context}}

Judge only the user's request as written: ignore improvements, extra analysis or anything the user did not ask for. If the last assistant reply answers the request, answer DONE. Only if a part of the request is missing or wrong, answer CONTINUE: <that missing part, as one short instruction>. Reply with that one line only."""

DESCRIPTION = (
    "Agent + Tools works on the request; a judge reads the transcript and answers "
    "DONE or CONTINUE with what is missing; the loop goes on (at most 3 rounds) "
    "until the judge is satisfied."
)


@workflow("goal-loop", name="Goal Loop", description=DESCRIPTION, start={"max_steps": 200})
def goal_loop(start):
    turn = append(a=start.history, b=start.message, label="Turn")
    history = turn.result
    for rounds in loop(history, max_iterations=3, label="Rounds (at most 3)"):
        work = agent_loop(
            agent=start.agent,
            history=history,
            persist=True,
            label="Work (Agent + Tools)",
        )
        judge = simple_agent(
            context=work.messages,
            agent="default",
            stream_mode="silent",
            prompt_template=JUDGE,
            label="Judge",
        )
        if "DONE" in judge.text[:40]:
            break
        # not done: the judge's note becomes the next user turn
        feedback = append(a=work.messages, b=judge.text, role="user", label="Judge feedback")
        history = feedback.result
    end = output()


LAYOUT = {
    "start": (50, 100),
    "turn": (330, 100),
    "rounds": (610, 100),
    "work": (890, 300),
    "judge": (1170, 300),
    "feedback": (1730, 300),
    "end": (2290, 100),
    "if_1": (1450, 300),
    "if_1_value": (1450, 450),
    "rounds_end": (2010, 100),
}
