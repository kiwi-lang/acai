"""Custom agent loop: the packaged Agent + Tools spelled out with nodes.

The source of definition.json, in code form (see acai.tasks.flow_dsl).
Regenerate the graph with ``acai workflow import --file workflow.py --id custom-agent-loop``
(run from /opt/acai); ``acai workflow export --id custom-agent-loop`` writes a graph
edited in the UI back as code.
"""

from acai.tasks.flow import (
    accumulate,
    agent_call,
    append,
    has_tool_calls,
    insert_system,
    loop,
    output,
    retrieve_memory,
    run_tool_calls,
    sampling_options,
    trim_context,
    workflow,
)

DESCRIPTION = (
    "An agent loop spelled out with nodes instead of the packaged Agent + Tools: "
    "memory, a system note, sampling options, then a loop (at most 20 rounds) of "
    "Trim Context → Agent Call → Has Tool Calls → Run Tool Calls (approval for "
    "risky tools); the messages the tools return are the next round's messages. "
    "Copy it and change any step."
)


@workflow(
    "custom-agent-loop",
    name="Custom Agent Loop",
    description=DESCRIPTION,
    start={"max_steps": 400},
)
def custom_agent_loop(start):
    memory = retrieve_memory(limit="5")
    turn = append(a=start.history, b=start.message, label="Append Message")
    note = insert_system(
        messages=turn.result,
        text=memory.knowledge_context,
        position="after_system",
        label="Memory Note",
    )
    sampling = sampling_options(temperature=0.7)
    messages = note.messages_out
    for rounds in loop(
        messages,
        max_iterations=20,
        label="Agent Loop (at most 20 rounds)",
        end_label="Next Round",
    ):
        trim = trim_context(messages=messages, keep_last=60)
        call = agent_call(
            agent=start.agent,
            context=trim.messages_out,
            options=sampling.options_out,
        )
        acc = accumulate(stream=call.stream)
        if has := has_tool_calls(tool_calls=acc.tool_calls):
            run = run_tool_calls(
                tool_calls=acc.tool_calls,
                messages=trim.messages_out,
                text=acc.text,
                approval="risky",
                persist=True,
            )
            messages = run.messages_out
            continue
        break
    end = output()


LAYOUT = {
    "start": (50, 100),
    "memory": (330, 100),
    "turn": (610, 100),
    "note": (890, 100),
    "sampling": (1170, 100),
    "rounds": (1450, 100),
    "trim": (1730, 300),
    "call": (2010, 300),
    "acc": (2290, 300),
    "has": (2570, 300),
    "run": (2850, 300),
    "end": (3410, 100),
    "rounds_end": (3130, 100),
}


# node ids in the graph (the editor's), by name in this code
IDS = {
    "end": "output",
}
