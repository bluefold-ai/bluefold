"""Static Python drilldown must retain structure and discard raw values."""

import ast
import json

from bluefold.project_python import analyze


def events(source, **kwargs):
    return analyze(ast.parse(source), **kwargs)


def links(results, kind):
    return {(e["fromName"], e["toName"]): e["line"] for e in results if e["kind"] == kind and "toName" in e}


def test_langgraph_steps_routes_and_model_calls_are_line_backed():
    rows = events('''from langgraph.graph import StateGraph as Graph
from langgraph.prebuilt import ToolNode
from helpers import load_model

async def answer(state):
    model = load_model().bind_tools(TOOLS)
    return await model.ainvoke(state)

builder = Graph(State)
builder.add_node(answer)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge("__start__", "answer")

def route(state):
    if state.done:
        return "__end__"
    return "tools"

builder.add_conditional_edges("answer", route)
builder.add_edge("tools", "answer")
app = builder.compile()
''')
    assert links(rows, "flow") == {
        ("START", "answer"): 12, ("answer", "tools"): 19,
        ("answer", "END"): 19, ("tools", "answer"): 20,
    }
    assert all(e["component"] == "LangGraph" for e in rows if e["kind"] == "flow")
    assert any(e["label"] == "tools" and e["line"] == 11 for e in rows if e["kind"] == "tool")
    assert links(rows, "tool") == {("answer", "bind_tools"): 6}
    assert links(rows, "call") == {("answer", "load_model"): 6, ("answer", "model.ainvoke"): 7,
                                  ("Module", "StateGraph"): 9, ("Module", "ToolNode"): 11}
    assert any(e["label"] == "Compile graph" and e["line"] == 21 for e in rows)
    assert {(e["toName"], e["condition"]) for e in rows if "condition" in e} == {
        ("tools", "if not state.done"), ("END", "if state.done"),
    }


def routed(body, mapping=""):
    return events(f'''from langgraph.graph import StateGraph, END
g = StateGraph(State)
g.add_node(answer)
g.add_node(lookup)
def route(state):
    {body}
g.add_conditional_edges("answer", route{mapping})
''')


def test_react_branch_labels_keep_decision_and_registration_lines_separate():
    rows = routed('''last_message = state.messages[-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError("PRIVATE")
    if not last_message.tool_calls:
        return "__end__"
    return "lookup"''')
    assert links(rows, "flow") == {("answer", "END"): 12, ("answer", "lookup"): 12}
    assert {(e["toName"], e["condition"], e["conditionLine"]) for e in rows if "condition" in e} == {
        ("END", "No tool calls", 9), ("lookup", "Has tool calls", 9),
    }
    assert "PRIVATE" not in json.dumps(rows)


def test_ternary_and_reordered_path_map_respect_the_return_value():
    rows = routed('return "lookup" if state else END')
    assert {(e["toName"], e["condition"], e["conditionLine"]) for e in rows if "condition" in e} == {
        ("END", "if not state", 6), ("lookup", "if state", 6),
    }
    rows = routed('''if message.tool_calls:
        return "PRIVATE_yes"
    else:
        return "PRIVATE_no"''', ', {"PRIVATE_no": END, "PRIVATE_yes": "lookup"}')
    assert {(e["toName"], e["condition"]) for e in rows if "condition" in e} == {
        ("END", "No tool calls"), ("lookup", "Has tool calls"),
    }
    assert "PRIVATE" not in json.dumps(rows)


def test_ambiguous_and_private_tests_have_no_condition_labels():
    for predicate in ("api_key", "PRIVATE", "state.secret", 'state["PRIVATE"]', "PRIVATE.tool_calls",
                      "state and retry", "state.done == 1"):
        rows = routed(f'return "lookup" if {predicate} else END')
        assert links(rows, "flow")
        assert "PRIVATE" not in json.dumps(rows)
        assert all("condition" not in e and "conditionLine" not in e for e in rows)
    for rows in [
        routed('return "lookup" if state else "lookup"'),
        routed('if retry:\n        return "lookup"\n    return "lookup" if state else END'),
        routed('return "lookup" if state else END\nroute = other_router'),
        routed('return "lookup" if state else END', ', {"other": "lookup", "stop": END}'),
    ]:
        assert links(rows, "flow")
        assert all("condition" not in e and "conditionLine" not in e for e in rows)


def test_private_graph_keys_are_never_copied_and_unknown_edges_are_not_invented():
    rows = events('''from langgraph.graph import StateGraph, START, END
g = StateGraph(State)
g.add_node("PRIVATE_customer", classify)
g.add_node("PRIVATE_step", fetch)
g.add_edge(START, "PRIVATE_customer")
g.add_conditional_edges("PRIVATE_customer", decide, {"PRIVATE_result": "PRIVATE_step", "PRIVATE_other": END})
g.add_edge("PRIVATE_step", destination)
g.add_edge("PRIVATE_customer", "not_registered")
other.add_edge("PRIVATE_step", END)
''')
    assert links(rows, "flow") == {("START", "classify"): 5, ("classify", "fetch"): 6, ("classify", "END"): 6}
    assert "PRIVATE" not in json.dumps(rows) and "not_registered" not in json.dumps(rows)


def test_import_aliases_instances_and_reassignments():
    rows = events('''from trl import SFTTrainer as Trainer
import vllm as serving
from langchain_core.tools import tool as register

@register
def lookup():
    return serving.LLM(model="PRIVATE")

trainer = Trainer()
trainer.train()
trainer = unknown
trainer.train()
''')
    calls = {e["line"]: e for e in rows if e["kind"] == "call"}
    assert calls[7]["component"] == "vLLM"
    assert calls[9]["component"] == calls[10]["component"] == "TRL"
    assert "component" not in calls[12]
    assert any(e["kind"] == "tool" and e["component"] == "LangChain" and e["label"] == "lookup" for e in rows)
    assert "PRIVATE" not in json.dumps(rows)
    assert all("component" not in e for e in events("from agents import Runner\nRunner.run()", packages=set()))


def test_definitions_entry_point_and_links_exclude_raw_paths_and_sensitive_identifiers():
    rows = events('''from .utils import fetch
def entry():
    return helper()
def helper():
    return fetch("PRIVATE raw source")
class Pipeline:
    def predict(self):
        return self.run()
    def run(self):
        return helper()
def readApiKey():
    pass
if __name__ == "__main__":
    entry()
''')
    assert links(rows, "call") == {
        ("entry", "helper"): 3, ("helper", "fetch"): 5,
        ("Pipeline.predict", "Pipeline.run"): 8, ("Pipeline.run", "helper"): 10, ("Module", "entry"): 14,
    }
    assert any(e["kind"] == "class" and e["label"] == "Pipeline" for e in rows)
    assert any(e["label"] == "Script entry" for e in rows)
    assert "PRIVATE" not in json.dumps(rows) and "readApiKey" not in json.dumps(rows)


def test_chained_builder_and_separate_compiled_graph():
    rows = events('''from langgraph.graph import StateGraph, END, START
graph = (StateGraph(State)
    .add_node("PRIVATE_alias", classify)
    .add_edge(START, "PRIVATE_alias")
    .add_edge("PRIVATE_alias", END)
    .compile())
graph.add_edge(START, END)
''')
    assert links(rows, "flow") == {("START", "classify"): 4, ("classify", "END"): 5}
    assert "PRIVATE" not in json.dumps(rows)


def test_event_budget_preserves_workflow_evidence():
    source = "import torch\n" + "torch.zeros(4)\n" * 90 + "from langgraph.graph import StateGraph\ng = StateGraph(State)\ng.compile()"
    rows = events(source)
    assert 0 < len(rows) <= 64 and rows == events(source)
    assert any(e["label"] == "Compile graph" for e in rows)
