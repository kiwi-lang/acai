"""Custom agent loop: the packaged Agent + Tools spelled out with nodes.

The source of definition.json, in code form (see acai.tasks.flow_dsl).
Regenerate the graph with ``acai workflow import --file workflow.py --id custom-agent-loop``
(run from /opt/acai); ``acai workflow export --id custom-agent-loop`` writes a graph
edited in the UI back as code.
"""
from acai.tasks.flow import *


@workflow("custom-agent-loop", name="Custom Agent Loop",
          start={"label": "Start", "max_steps": 400})
def custom_agent_loop(start):
    """An agent loop spelled out with nodes instead of the packaged Agent + Tools: memory, a system note, sampling options, then a loop (at most 20 rounds) of Trim Context → Agent Call → Has Tool Calls → Run Tool Calls (approval for risky tools); the messages the tools return are the next round's messages. Copy it and change any step."""
    memory = retrieve_memory(limit="5", label="Retrieve Memory")
    turn = append(a=start.history, b=start.message, label="Append Message")
    note = insert_system(messages=turn.result, text=memory.knowledge_context,
                         position="after_system", label="Memory Note")
    sampling = sampling_options(temperature=0.7, label="Sampling")
    messages = note.messages_out
    for rounds in loop(messages, max_iterations=20, label="Agent Loop (at most 20 rounds)",
                       end_label="Next Round"):
        trim = trim_context(messages=messages, keep_last=60, label="Trim Context")
        call = agent_call(agent=start.agent, context=trim.messages_out,
                          options=sampling.options_out, label="Agent Call")
        acc = accumulate(stream=call.stream, label="Accumulate")
        if not (has := has_tool_calls(tool_calls=acc.tool_calls, label="Has Tool Calls")):
            break  # a plain reply: done
        run = run_tool_calls(tool_calls=acc.tool_calls, text=acc.text, messages=trim.messages_out,
                             approval="risky", persist=True, label="Run Tool Calls")
        messages = run.messages_out
    output = output(label="Output")
