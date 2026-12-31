"""Line-level evidence from Python syntax. Never evaluate expressions or copy source text."""

import ast
import re
from collections import defaultdict

from . import agent_discovery, code_files

_LIMIT = 64
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_METHODS = {
    "bind_tools": "Binds tools to a runnable",
    "invoke": "Invokes a runnable",
    "ainvoke": "Invokes a runnable asynchronously",
    "stream": "Requests streamed results",
    "astream": "Requests an asynchronous stream",
    "from_pretrained": "Loads a pretrained artifact",
    "generate": "Requests generation",
    "train": "Calls the training method",
    "evaluate": "Calls the evaluation method",
    "backward": "Requests gradient computation",
    "StateGraph": "Builds a graph around shared state",
    "ToolNode": "Wraps tools for use in a workflow",
    "SFTTrainer": "Constructs a supervised fine-tuning trainer",
    "DPOTrainer": "Constructs a preference optimization trainer",
    "LLM": "Constructs a model interface",
}


def _safe(name):
    if not name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name):
        return False
    words = re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()
    return not code_files._SENSITIVE.search(words) and not re.search(r"(?:^sk_|^ghp_|[a-f0-9]{24})", words)


def _framework(path, packages):
    # Use the same package aliases as the architecture map. Files inside the
    # project can shadow installed packages, so respect the scanner's resolution.
    from . import project_scan_signals as signals

    module = path.partition(".")[0]
    package = ("google-adk" if path == "google.adk" or path.startswith("google.adk.") else
               "openai-agents" if module == "agents" else module.replace("_", "-"))
    if packages is not None and package not in packages:
        return None
    for table in (agent_discovery._FRAMEWORKS, agent_discovery._TELEMETRY, signals._SERVING,
                  signals._TRAINING, signals._INFRA, {"Transformers": ("transformers",)}):
        if matches := agent_discovery._matches([package], table):
            return matches[0]
    return None


def _name(node):
    if isinstance(node, ast.Name) and _safe(node.id):
        return node.id
    if isinstance(node, ast.Attribute) and _safe(node.attr):
        if isinstance(node.value, ast.Name) and _safe(node.value.id):
            return f"{node.value.id}.{node.attr}"
        return node.attr
    return None


def _arg(call, position, key):
    return call.args[position] if len(call.args) > position else next((k.value for k in call.keywords if k.arg == key), None)


def _literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _destinations(node):
    if isinstance(node, ast.Dict):
        return node.values
    if isinstance(node, (ast.List, ast.Tuple)):
        return node.elts
    if isinstance(node, ast.IfExp):
        return [node.body, node.orelse]
    return [node]


def _binary_route(function, values):
    """Recognize two terminal returns. Never turn arbitrary source into a label."""
    if function.decorator_list or len(values) != 2:
        return None
    body = function.body
    last = body[-1]
    if isinstance(last, ast.Return) and isinstance(last.value, ast.IfExp):
        test = last.value.test
        choices = [last.value.body, last.value.orelse]
    else:
        if isinstance(last, ast.If):
            branch, other = last, last.orelse
        elif len(body) >= 2 and isinstance(body[-2], ast.If) and not body[-2].orelse:
            branch, other = body[-2], [last]
        else:
            return None
        if not (len(branch.body) == len(other) == 1 and isinstance(branch.body[0], ast.Return)
                and isinstance(other[0], ast.Return)):
            return None
        test = branch.test
        choices = [branch.body[0].value, other[0].value]
    # Match AST identities, including order. An unrelated return, a nested
    # condition or another definition of the same name makes this ambiguous.
    if choices != values:
        return None
    negative = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
    predicate = test.operand if negative else test
    if isinstance(predicate, ast.Attribute) and not (isinstance(predicate.value, ast.Name) and _safe(predicate.value.id)):
        return None
    key = _name(predicate)
    if key in {"tool_calls", "has_tool_calls"} or isinstance(predicate, ast.Attribute) and predicate.attr == "tool_calls":
        labels = ("Has tool calls", "No tool calls")
    elif key in {"state", "done", "retry", "should_continue", "state.done", "state.is_last_step"}:
        labels = ("if " + key, "if not " + key)
    else:
        return None
    return test.lineno, labels[::-1] if negative else labels


def _route_conditions(binary, values, mapping, destinations):
    if not binary or len(values) != 2 or len(destinations) != 2 or not all(destinations) or destinations[0] == destinations[1]:
        return {}
    line, labels = binary
    if mapping is not None:
        # The order of a path map can differ from that of the returns.
        if not isinstance(mapping, ast.Dict):
            return {}
        keys = [_literal(key) for key in mapping.keys]
        choices = [_literal(value) for value in values]
        if None in choices or len(set(choices)) != 2 or set(keys) != set(choices):
            return {}
        labels = [labels[choices.index(key)] for key in keys]
    return {target: (label, line) for target, label in zip(destinations, labels, strict=True)}


class _Graph:
    """Translate literal step keys to known Python symbols, never to arbitrary user strings."""

    def __init__(self):
        self.steps = {"__start__": "START", "__end__": "END"}

    def step(self, node, imports):
        if isinstance(node, ast.Name):
            origin, component = imports.get(node.id, ("", None))
            if component == "LangGraph" and origin in ("START", "END"):
                return origin
        if isinstance(node, ast.Attribute) and node.attr in ("START", "END") and isinstance(node.value, ast.Name):
            if imports.get(node.value.id, ("", None))[1] == "LangGraph":
                return node.attr
        return self.steps.get(_literal(node))

    def register(self, call, imports):
        node = _arg(call, 0, "node")
        action = _arg(call, 1, "action") or node
        symbol = _name(action)
        key = _literal(node) if action is not node else symbol
        if key is None:
            return None, False
        tool = False
        if isinstance(action, ast.Call):
            target = _name(action.func)
            tool = imports.get(target) == ("ToolNode", "LangGraph") or (
                isinstance(action.func, ast.Attribute) and action.func.attr == "ToolNode"
                and imports.get(_name(action.func.value), ("", None))[1] == "LangGraph"
            )
        label = "tools" if tool and key == "tools" else symbol
        if not label or label in self.steps.values():
            label = f"Step {len(self.steps) - 1}"
        self.steps[key] = label
        return label, tool


class _Evidence(ast.NodeVisitor):
    def __init__(self, packages):
        self.packages = packages
        self.events = defaultdict(list)
        self.imports = {}
        self.instances = {}
        self.graphs = {}
        self.scope = "Module"
        self.returns = defaultdict(list)
        self.conditions = {}
        self.definitions = {}
        self.methods = {}

    def visit_Module(self, node):
        # Function bodies may reference definitions later in the module.
        self.definitions = {n.name: n for n in node.body if isinstance(n, (*_FUNCTIONS, ast.ClassDef)) and _safe(n.name)}
        self.generic_visit(node)

    def visit_If(self, node):
        test = node.test
        if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                and isinstance(test.left, ast.Name) and test.left.id == "__name__"
                and _literal(test.comparators[0]) == "__main__"):
            self.emit(node, "flow", "Script entry", "Runs this block when the file is launched directly.", priority=1)
        self.generic_visit(node)

    def emit(self, node, kind, label, detail, component=None, source=None, target=None, *, priority=2, condition=None):
        if not label or len(self.events[priority]) >= _LIMIT:
            return
        # A multiline fluent call starts at the builder, but its method name
        # ends on the line containing the actual operation.
        line = node.func.end_lineno if isinstance(node, ast.Call) else node.lineno
        event = dict(kind=kind, line=line or node.lineno, label=label, detail=detail)
        if component:
            event["component"] = component
        if source and target:
            event.update(fromName=source, toName=target)
        if condition:
            event["condition"], event["conditionLine"] = condition
        self.events[priority].append(event)

    def visit_Import(self, node):
        for alias in node.names:
            prefix = node.module if isinstance(node, ast.ImportFrom) else None
            path = f"{prefix}.{alias.name}" if prefix else alias.name
            name = alias.asname or alias.name.partition(".")[0]
            if not _safe(name) or not all(_safe(part) for part in path.split(".")):
                continue
            local = isinstance(node, ast.ImportFrom) and node.level
            component = None if local else _framework(path, self.packages)
            symbol = alias.name.rpartition(".")[2]
            self.conditions.pop(name, None)
            self.imports[name] = symbol, component
            if component:
                self.emit(node, "import", symbol, f"Imports {symbol} from {component}.", component, priority=4)

    visit_ImportFrom = visit_Import

    def visit_FunctionDef(self, node):
        name = node.name if _safe(node.name) else None
        is_class = isinstance(node, ast.ClassDef)
        if name:
            self.forget(name)
            if is_class:
                methods = sum(isinstance(n, _FUNCTIONS) for n in node.body)
                detail = f"Defines {methods} method{'s' if methods != 1 else ''}."
            else:
                count = len(node.args.posonlyargs) + len(node.args.args) + len(node.args.kwonlyargs)
                form = "Asynchronous function" if isinstance(node, ast.AsyncFunctionDef) else "Function"
                detail = f"{form} with {count} named parameter{'s' if count != 1 else ''}."
            if self.scope and self.scope != "Module":
                name = f"{self.scope.split('.')[-1]}.{name}"
            self.emit(node, "class" if is_class else "function", name, detail)
            for deco in node.decorator_list:
                key = _name(deco.func if isinstance(deco, ast.Call) else deco)
                attr, component = self.imports.get(key, ("", None))
                if attr in ("tool", "function_tool") and component:
                    self.emit(deco, "tool", name, f"Exposes {name} as a tool.", component, priority=1)
        old = self.scope, self.imports, self.instances, self.graphs, self.methods, self.conditions
        self.scope = name
        self.conditions = self.conditions.copy()
        self.imports, self.instances, self.graphs = self.imports.copy(), self.instances.copy(), self.graphs.copy()
        if is_class:
            self.methods = {n.name: f"{name}.{n.name}" for n in node.body if name and isinstance(n, _FUNCTIONS) and _safe(n.name)}
        else:
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                self.forget(arg.arg)
        for statement in node.body:
            self.visit(statement)
        self.scope, self.imports, self.instances, self.graphs, self.methods, self.conditions = old
        if name and not is_class and len(self.conditions) < _LIMIT and (labels := _binary_route(node, self.returns.get(name, ()))):
            self.conditions[name] = labels

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

    def visit_Return(self, node):
        if self.scope and len(self.returns[self.scope]) < _LIMIT:
            self.returns[self.scope].extend(_destinations(node.value)[:_LIMIT])
        self.generic_visit(node)

    def forget(self, name):
        self.conditions.pop(name, None)
        self.instances.pop(name, None)
        self.graphs.pop(name, None)
        self.imports.pop(name, None)

    def visit_Assign(self, node):
        self.generic_visit(node)
        if not isinstance(node.value, ast.Call):
            binding = None
        else:
            binding = self.resolve(node.value.func)
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if not isinstance(target, ast.Name):
                continue
            self.forget(target.id)
            if binding and binding[1]:
                self.instances[target.id] = binding[1]
                if node.value in self.graphs:
                    self.graphs[target.id] = self.graphs[node.value]

    visit_AnnAssign = visit_Assign

    def resolve(self, func):
        if isinstance(func, ast.Name):
            return self.imports.get(func.id, (func.id, None))
        if isinstance(func, ast.Attribute):
            parent = _name(func.value)
            if func.value in self.graphs:
                return func.attr, "LangGraph"
            return func.attr, self.instances.get(parent) or self.imports.get(parent, ("", None))[1]
        return None, None

    def transition(self, graph, call, method):
        conditions = {}

        def record(label, detail, source=None, target=None, kind="flow"):
            self.emit(call, kind, label, detail, "LangGraph", source, target, priority=0, condition=conditions.get(target))

        if method == "add_node":
            name, tool = graph.register(call, self.imports)
            if name:
                record(name, "Registers a tool execution step." if tool else "Registers a workflow step.", kind="tool" if tool else "flow")
            return
        if method == "compile":
            record("Compile graph", "Compiles the declared steps and routes into a runnable.")
            return
        branch = method == "add_conditional_edges"
        key = "source" if branch else "key" if method.startswith("set_") else "start_key"
        start = _arg(call, 0, key)
        source = "START" if method == "set_entry_point" else graph.step(start, self.imports)
        if method == "set_finish_point":
            target = graph.step(start, self.imports)
            source, destinations = target, ["END"]
        elif method == "set_entry_point":
            destinations = [graph.step(start, self.imports)]
        elif method == "add_edge":
            destinations = [graph.step(_arg(call, 1, "end_key"), self.imports)]
        elif branch:
            router = _arg(call, 1, "path")
            route = _name(router)
            mapping = _arg(call, 2, "path_map")
            returned = self.returns.get(route, ())
            values = _destinations(mapping) if mapping else returned
            destinations = [graph.step(value, self.imports) for value in values]
            if isinstance(router, ast.Name):
                conditions = _route_conditions(self.conditions.get(route), returned, mapping, destinations)
        else:
            return
        linked = False
        for target in dict.fromkeys(destinations):
            if source and target:
                detail = (f"Possible branch selected by {route or 'a routing function'}." if branch else "Declared workflow transition.")
                record(f"{source} → {target}", detail, source, target)
                linked = True
        if not linked:
            record("Conditional route" if branch else "Transition", "The scan could not resolve both endpoints.")

    def visit_Call(self, node):
        self.generic_visit(node)
        func = node.func
        name = _name(func)
        if not name:
            return
        method, component = self.resolve(func)
        if component == "LangGraph" and method in ("StateGraph", "MessageGraph"):
            self.graphs[node] = _Graph()
        if isinstance(func, ast.Attribute) and (graph := self.graphs.get(func.value) or self.graphs.get(_name(func.value))):
            if method in {"add_node", "add_edge", "add_conditional_edges", "set_entry_point", "set_finish_point", "compile"}:
                self.transition(graph, node, method)
                if method != "compile":
                    self.graphs[node] = graph
                return
        if isinstance(func, ast.Name) and method != func.id and _safe(method):
            name = method
        if name.startswith(("self.", "cls.")) and method in self.methods:
            name = self.methods[method]
            detail = "Calls a method defined on this class."
        elif method in _METHODS and (component or isinstance(func, ast.Attribute)):
            detail = _METHODS[method] + "."
        elif component:
            detail = f"Calls {component} through {name}."
        elif isinstance(func, ast.Name) and (func.id in self.definitions or func.id in self.imports):
            detail = "Calls an imported symbol." if func.id in self.imports else "Calls a locally defined symbol."
        elif isinstance(func, ast.Attribute) and name.split(".")[0] in self.imports:
            detail = "Calls a method on an imported symbol."
        else:
            return
        kind = "tool" if method == "bind_tools" else "call"
        self.emit(node, kind, name, detail, component, self.scope, name, priority=1 if component or method in _METHODS else 3)


def analyze(tree: ast.AST, *, packages=None) -> list[dict]:
    """Return at most 64 events, preferring workflow steps and calls to imports."""
    evidence = _Evidence(packages)
    try:
        evidence.visit(tree)
    except RecursionError:
        # Highly nested expressions should not discard the scanner's other findings.
        pass
    rows = [event for priority in sorted(evidence.events) for event in evidence.events[priority]][:_LIMIT]
    calls = defaultdict(dict)
    for event in rows:
        if event["kind"] in ("call", "tool") and "fromName" in event:
            calls[event["fromName"]][event["toName"]] = None
    for event in rows:
        if event["kind"] == "function" and (targets := calls.get(event["label"])):
            event["detail"] += " Calls " + ", ".join(list(targets)[:3]) + "."
    return sorted(rows, key=lambda event: event["line"])
