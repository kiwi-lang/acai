"""Per-call tool loop: the Custom Agent Loop with each tool call handled on its own.

The source of definition.json, in code form (see acai.tasks.flow_dsl).
Regenerate the graph with ``acai workflow import --file workflow.py --id per-call-tools``
(run from /opt/acai).
"""

from acai.tasks.flow import (
    accumulate,
    agent_call,
    append,
    approve_tool_call,
    collect,
    each,
    has_tool_calls,
    loop,
    output,
    run_tool_call,
    split_tool_calls,
    tool_round_messages,
    trim_context,
    workflow,
)

DESCRIPTION = (
    "An agent loop that decides about every tool call: Split Tool Calls → For "
    "Each call → Approve Tool Call (saved rules, then ask before risky tools) → "
    "Run Tool Call, or the denial as the answer → Tool Round Messages builds the "
    "next round's messages. Change the body of the For Each to skip, replace or "
    "reroute calls."
)


@workflow(
    "per-call-tools",
    name="Per-Call Tool Loop",
    description=DESCRIPTION,
    start={"max_steps": 800},
)
def per_call_tools(start):
    turn = append(a=start.history, b=start.message, label="Append Message")
    messages = turn.result
    for rounds in loop(
        messages,
        max_iterations=20,
        label="Agent Loop (at most 20 rounds)",
        end_label="Next Round",
    ):
        trim = trim_context(messages=messages, keep_last=60)
        call = agent_call(agent=start.agent, context=trim.messages_out)
        acc = accumulate(stream=call.stream)
        if has := has_tool_calls(tool_calls=acc.tool_calls):
            split = split_tool_calls(tool_calls=acc.tool_calls, text=acc.text)
            for item in each(split.calls, label="For Each Call"):
                if gate := approve_tool_call(call=item, approval="risky"):
                    run = run_tool_call(call=gate.call_out)
                    message = run.message
                else:
                    message = gate.message
                collect(message)
            tools = tool_round_messages(
                messages=trim.messages_out,
                text=acc.text,
                tool_calls=acc.tool_calls,
                results=item.results,
            )
            messages = tools.messages_out
            continue
        break
    end = output()


LAYOUT = {
    "start": (50, 100),
    "turn": (330, 100),
    "rounds": (610, 100),
    "trim": (890, 300),
    "call": (1170, 300),
    "acc": (1450, 300),
    "has": (1730, 300),
    "split": (2010, 300),
    "item": (2290, 300),
    "gate": (2570, 500),
    "run": (2850, 500),
    "tools": (3130, 300),
    "end": (3690, 100),
    "rounds_end": (3410, 100),
}


# node ids in the graph (the editor's), by name in this code
IDS = {
    "end": "output",
}
