"""Codebase solve: implement a ticket, check it with the project's build and
tests, and hand the failures back to the agent until the checks pass.

The run graph of the ``solver`` role of the ``codebase`` tracker workflow
(``acai/tracker/workflows/codebase.yaml``).  The Ticket node gives the clone
and the ``checks`` command (the role's, else the project's); with no checks
the agent's work is the result.  When the checks still fail after the last
round, Ticket Outcome sends the ticket to the workflow's error state with the
failing output as a note (otherwise the agent's ``STATE:`` line decides).

The source of definition.json, in code form (see acai.tasks.flow_dsl).
Regenerate the graph with
``acai workflow import --file workflow.py --id codebase-solve``.
"""

from acai.tasks.flow import (agent_loop, append, expression, loop, output, shell, ticket,
                             ticket_outcome, workflow)

DESCRIPTION = (
    "Tracker solver: Agent + Tools implements the ticket in its clone, then the "
    "project's checks command (build + tests) runs there; on failure its output goes "
    "back to the agent, at most 4 rounds. Still failing: the error state."
)

ROUNDS = 4

FEEDBACK = (
    "'The checks failed (exit code ' + str(exit_code) + '). Find the cause, fix it, "
    "commit, run the checks again, then reply with your summary and STATE line.\\n\\n```\\n' "
    "+ (stdout + '\\n' + stderr).strip()[-6000:] + '\\n```'"
)


@workflow("codebase-solve", name="Codebase Solve", description=DESCRIPTION,
          start={"max_steps": 400})
def codebase_solve(start):
    tk = ticket(label="Ticket")
    turn = append(a=start.history, b=start.message, label="Turn")
    history = turn.result
    for rounds in loop(history, max_iterations=ROUNDS, label="Rounds (at most 4)"):
        work = agent_loop(
            agent=start.agent,
            history=history,
            persist=True,
            label="Work (Agent + Tools)",
        )
        if not tk.has_checks:
            break
        run = shell(command=tk.checks, cwd=tk.worktree, timeout=3600, label="Checks")
        if run.exit_code == 0:
            break
        failure = expression(exit_code=run.exit_code, stdout=run.stdout,
                             stderr=run.stderr, expression=FEEDBACK, label="Failure report")
        if rounds.index >= ROUNDS - 1:
            # the last round and still failing: the tracker decides what is next
            ticket_outcome(state="error", note=failure.value, label="Checks failed")
            break
        # failed: the output becomes the next user turn
        feedback = append(a=work.messages, b=failure.value, role="user",
                          label="Checks feedback")
        history = feedback.result
    end = output()


LAYOUT = {
    "start": (50, 100),
    "tk": (50, 320),
    "turn": (330, 100),
    "rounds": (610, 100),
    "work": (890, 300),
    "if_1": (1170, 300),
    "run": (1450, 300),
    "if_2": (1730, 300),
    "if_2_value": (1730, 470),
    "failure": (2010, 470),
    "if_3": (2010, 300),
    "if_3_value": (2010, 620),
    "ticket_outcome": (2290, 160),
    "feedback": (2290, 400),
    "rounds_end": (2570, 100),
    "end": (2850, 100),
}
