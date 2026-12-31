"""Static JS evidence never executes project code or persists arbitrary literals."""

import json

from bluefold.project_javascript import analyze, analyze_module


def links(events, kind):
    return {(e["fromName"], e["toName"]): e for e in events if e["kind"] == kind and "fromName" in e}


def test_graph_alias_and_chained_steps_resolve_handlers_and_model_calls():
    events, modules = analyze_module("""import { StateGraph as Flow, START as begin, END } from "@langchain/langgraph"
import { ChatOpenAI } from "@langchain/openai"
import { lookup } from "./PRIVATE_helpers"
const model = new ChatOpenAI({ apiKey: "PRIVATE_TOKEN" })
export async function respond(state: State) {
  return model.invoke(await lookup(state))
}
const decide = (state: State) => state.done
const workflow = new Flow<State>(schema)
  .addNode("PRIVATE_label", respond)
  .addEdge(begin, "PRIVATE_label")
  .addConditionalEdges("PRIVATE_label", decide, {PRIVATE_again: "PRIVATE_label", done: END})
  .compile()
export const execute = async (state: State) => workflow.stream(state)
""")
    assert modules == ["@langchain/langgraph", "@langchain/openai", "./PRIVATE_helpers"]
    calls = links(events, "call")
    assert calls["respond", "model.invoke"]["line"] == 6
    assert calls["respond", "model.invoke"]["component"] == "LangChain"
    assert calls["respond", "lookup"]["line"] == 6
    assert calls["execute", "workflow.stream"]["component"] == "LangGraph"
    flows = links(events, "flow")
    assert set(flows) == {("START", "respond"), ("respond", "respond"), ("respond", "END")}
    assert flows["START", "respond"]["line"] == 11
    assert flows["respond", "respond"]["component"] == "LangGraph"
    assert "branch selected by decide" in flows["respond", "respond"]["detail"]
    assert "PRIVATE" not in json.dumps(events)


def test_typescript_class_and_arrow_functions_show_callers():
    events = analyze("""export class Worker {
  async run(input: string): Promise<string> { return this.prepare(input) }
  prepare(input: string) { return format(input) }
}
const format = (input: string): string => input.trim();
export function Output(props: Props) { return <div>{format(props.value)}</div> }
""")
    definitions = {e["label"]: e for e in events if e["kind"] in {"function", "class"}}
    assert definitions["Worker"]["kind"] == "class"
    assert "run" in definitions["Worker"]["detail"] and "prepare" in definitions["Worker"]["detail"]
    assert "async" in definitions["Worker.run"]["detail"].lower()
    assert definitions["format"]["line"] == 5
    assert set(links(events, "call")) == {("Worker.run", "Worker.prepare"), ("Worker.prepare", "format"), ("Output", "format")}


def test_commonjs_aliases_dynamic_imports_and_reexports():
    events, modules = analyze_module("""const { Agent: Bot, tool: makeTool, run: execute } = require("@openai/agents")
export * from "./shared"
const tools = makeTool({ name: "PRIVATE_tool" })
const bot = new Bot({ tools: [tools] })
const ask = async q => execute(bot, q)
const client = await import("@anthropic-ai/claude-agent-sdk")
client.query({ prompt: "PRIVATE_prompt" })
import("./PRIVATE_" + suffix)
export { observe as trace } from "@opentelemetry/api"
""")
    assert modules == ["@openai/agents", "./shared", "@anthropic-ai/claude-agent-sdk", "@opentelemetry/api"]
    assert links(events, "call")["ask", "execute"]["component"] == "OpenAI Agents SDK"
    assert links(events, "tool")["Module", "makeTool"]["line"] == 3
    assert links(events, "call")["Module", "client.query"]["component"] == "Claude Agent SDK"
    assert any(e["component"] == "OpenTelemetry" and e["label"] == "trace" for e in events if "component" in e)
    assert "PRIVATE" not in json.dumps(events)


def test_no_code_or_imports_fabricated_from_literals_comments_or_sensitive_names():
    template = chr(96)
    events, modules = analyze_module("""// import { run } from "@openai/agents"
/* function Fake() { run(); }
import "langsmith" */
const comment = 'import "@langchain/langgraph"; function unsafe(){}'
const body = "require('langfuse')"
const demo = TEMPLATE import 'langsmith'
function danger() { run() } TEMPLATE
function getApiKey() {}
function PRIVATE_example() {}
const ghp_abcdefghijklmnopqrstuv = () => 0;
const pattern = /run()/;
function run() {}
""".replace("TEMPLATE", template))
    assert not modules
    assert [(e["line"], e["label"]) for e in events] == [(12, "run")]


def test_declarations_and_calls_are_bounded_and_tolerate_partial_code():
    sample = "".join(f"function local{i}() {{}}\n" for i in range(400))
    sample += 'import { run } from "@openai/agents"; run(bot); function partial('
    events = analyze(sample)
    assert len(events) == 64
    assert links(events, "call")["Module", "run"]["component"] == "OpenAI Agents SDK"
    assert events == analyze(sample)


def test_arguments_do_not_inherit_sdk_from_global_scope():
    events = analyze("""import {
  Agent, run
} from "@openai/agents"
const client = new Agent({})
function handle(run: Callback) { run() }
const poll = client => client.run()
function request() { return client.run() }
""")
    assert set(links(events, "call")) == {("Module", "Agent"), ("request", "client.run")}
    assert {e["line"] for e in events if e["kind"] == "import"} == {2}


def test_distinct_graphs_keep_their_own_routes_and_dynamic_branches_remain_unknown():
    events = analyze("""import { StateGraph, START, END } from "@langchain/langgraph"
import { load, write } from "./handlers"
const a = new StateGraph(schema).addNode("one", load)
const b = new StateGraph(schema).addNode("one", write)
a.addEdge(START, 'one')
b.addConditionalEdges("one", chooser, ["one", END])
a.addConditionalEdges("one", runtime)
const partial = ( =>
""")
    assert set(links(events, "flow")) == {("START", "load"), ("write", "write"), ("write", "END")}
    assert any(e["line"] == 7 and "could not resolve" in e["detail"] for e in events)
