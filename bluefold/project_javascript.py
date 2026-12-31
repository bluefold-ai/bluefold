"""Bounded JavaScript and TypeScript observations. No project code is loaded or evaluated."""

import re

from . import agent_discovery, code_files

# A conservative lexer for the syntax used below. Keep quoted text opaque, including
# template expressions. Only module specifiers and graph step identities are read.
_TOKEN = re.compile(
    r"""//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)|"""
    r""""(?:\\[\s\S]|[^"\\])*+(?:"|\Z)|'(?:\\[\s\S]|[^'\\])*+(?:'|\Z)|"""
    r"""\x60(?:\\[\s\S]|[^\x60\\])*+(?:\x60|\Z)|"""
    r"""[A-Za-z_$][\w$]*|=>|\?\.|\s+|."""
)
_NAME = re.compile(r"[a-zA-Z_$][a-zA-Z0-9_$]{0,47}")
_UNSAFE = re.compile(r"secret|password|passwd|token|api_?key|credential|private|authorization|(?:^|_)(?:sk|ghp)_|[a-f0-9]{24}", re.I)
_REGEX = re.compile(r"/(?:\\.|[^/\\\n])++/[a-z]*")
_SPECIFIER = re.compile(r"['\"]([.@\w/-]{1,180})['\"]")
_PAIRS = {"(": ")", "{": "}", "[": "]"}
_ACTIONS = {
    "invoke": "Invokes the configured runnable", "stream": "Requests streaming output",
    "batch": "Submits a batch", "run": "Starts an agent run", "query": "Submits a query",
    "createAgent": "Builds an agent", "createReactAgent": "Builds a ReAct agent",
    "bindTools": "Binds tools to the model", "tool": "Defines a callable tool",
    "compile": "Compiles the workflow", "StateGraph": "Builds a state graph",
    "Agent": "Constructs an agent", "ToolNode": "Builds a tool execution step",
}
_LIMIT = 64


def _name(word):
    return (_NAME.fullmatch(word) and not _UNSAFE.search(word)
            and not code_files._SENSITIVE.search(re.sub(r"([a-z])([A-Z])", r"\1_\2", word).lower()))


def _tokens(text):
    words, lines, pairs, stack = [], [], {}, []
    line, pos = 1, 0
    text = text[:256 * 1024].replace("\r\n", "\n").replace("\r", "\n")
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        word, pos = match[0], match.end()
        if word == "/" and (not words or words[-1] in {"=", "(", "[", ",", "return", "=>"}):
            if literal := _REGEX.match(text, match.start()):
                pos = literal.end()
                continue
        start, line = line, line + word.count("\n")
        if word.isspace() or word.startswith(("//", "/*")):
            continue
        i = len(words)
        if word in _PAIRS:
            stack.append(i)
        elif stack and word == _PAIRS[words[stack[-1]]]:
            left = stack.pop()
            pairs[left] = i
            pairs[i] = left
        words.append(word)
        lines.append(start)
        if len(words) == 32768:
            break
    return words, lines, pairs


def _imports(words, pairs):
    for i, word in enumerate(words):
        if word not in {"import", "export", "require"} or (i and words[i - 1] in {".", "?."}):
            continue
        start = end = i + 1
        if words[start] == "(" and words[start + 2] == ")":
            literal = words[start + 1]
            equals = i - 2 if i and words[i - 1] == "await" else i - 1
            if equals >= 2 and words[equals] == "=":
                start, end = pairs.get(equals - 1, equals - 1), equals
        elif word == "import" and words[start].startswith(("'", '"')):
            literal = words[start]
        elif word != "require" and (words[start] in {"{", "*"} or _name(words[start])):
            if words[start] == "type":
                start += 1
            if word == "export" and words[start] not in {"{", "*"}:
                continue
            end = start
            while end < start + 256 and words[end] not in {"from", ";", "", "="}:
                end += 1
            if words[end] != "from":
                continue
            literal = words[end + 1]
        else:
            continue
        if match := _SPECIFIER.fullmatch(literal):
            yield i, word, match[1], start, words[start:end]


def _bindings(fields):
    for j, name in enumerate(fields):
        if not _name(name) or name in {"type", "as"}:
            continue
        if j and fields[j - 1] in {"as", ":"}:
            continue
        alias = fields[j + 2] if j + 2 < len(fields) and fields[j + 1] in {"as", ":"} else name
        if _name(alias):
            yield j, name, alias
    if fields[:2] == ["*", "as"] and len(fields) == 3 and _name(fields[2]):
        yield 2, fields[2], fields[2]


def _seek(words, start, stops):
    for i in range(start, min(len(words), start + 40)):
        if words[i] in stops:
            return i
    return -1


def _parameters(words, head, pairs):
    if words[head] != "(":
        return {words[head]}
    # Only use parameter names to avoid mistaking a local argument for an imported SDK.
    return {words[n] for n in range(head + 1, min(pairs[head], head + 128)) if words[n - 1] in {"(", ","}}


def _definitions(words, lines, pairs):
    """Locate a limited set of declaration shapes and their lexical body spans."""
    owner, until = None, -1
    for i, word in enumerate(words):
        if i >= until:
            owner = None
        if not (owner or words[i - 1] in {"class", "const", "let", "var", "function"}) or not _name(word):
            continue
        previous = words[i - 1]
        if previous == "class":
            start = _seek(words, i + 1, {"{", ";"})
            if words[start] == "{" and start in pairs:
                owner, until = word, pairs[start]
                yield i, "class", word, start, until, set()
            continue
        if previous in {"const", "let", "var"}:
            eq = _seek(words, i + 1, {"=", ";", ","})
            if words[eq] != "=":
                continue
            head = eq + 1 + (words[eq + 1] == "async")
            if words[head] == "<":
                head = _seek(words, head + 1, {">", ";"}) + 1
            if words[head] == "function":
                head += 1
            elif (_name(words[head]) and words[head + 1] == "=>") or (words[head] == "(" and head in pairs):
                arrow = head + 1 if words[head] != "(" else pairs[head] + 1
                if words[arrow] == ":":
                    arrow = _seek(words, arrow, {"=>", ";", "{"})
                if words[arrow] != "=>":
                    continue
                start = arrow + 1
                end = pairs.get(start) if words[start] == "{" else None
                if end is None:
                    end = start
                    while end < start + 128 and words[end] not in {";", "", ","} and (end == start or lines[end] == lines[start]):
                        end = pairs.get(end, end) + 1 if words[end] in _PAIRS else end + 1
                yield i, "function", word, start, end, _parameters(words, head, pairs)
                continue
            else:
                continue
        elif previous == "function" or owner and previous in {"{", "}", ";", "async", "static", "public", "protected"}:
            head = i + 1
            if words[head] == "<":
                head = _seek(words, head + 1, {">", ";"}) + 1
        else:
            continue
        if words[head] != "(" or head not in pairs or word in {"if", "for", "switch", "while", "catch"}:
            continue
        start = pairs[head] + 1
        if words[start] == ":":
            start = _seek(words, start, {"{", ";"})
        if words[start] == "{" and start in pairs:
            yield i, "function", f"{owner}.{word}" if owner and previous != "function" else word, start, pairs[start], _parameters(words, head, pairs)


def analyze_module(text: str) -> tuple[list[dict], list[str]]:
    """Return local evidence and separate module specifiers for internal reference resolution."""
    words, lines, pairs = _tokens(text)
    # Empty sentinels simplify bounded lookahead on malformed or truncated sources.
    words.extend([""] * 8)
    modules, bindings, events = [], {}, []

    def add(i, kind, label, detail, component=None, edge=None):
        event = dict(kind=kind, label=label, line=lines[i], detail=detail)
        if component:
            event["component"] = component
        if edge:
            event.update(fromName=edge[0], toName=edge[1])
        events.append(event)

    for i, action, module, start, fields in _imports(words, pairs):
        if len(modules) >= 256:
            break
        modules.append(module)
        package = "/".join(module.split("/")[:2]) if module.startswith("@") else module.split("/")[0]
        matches = agent_discovery._matches([package], agent_discovery._FRAMEWORKS | agent_discovery._TELEMETRY)
        component = matches[0] if matches else None
        origin = component or ("a local module" if module.startswith(".") else "an external module")
        names = list(_bindings(fields))[:24]
        for offset, name, alias in names:
            verb = "Re-exports" if action == "export" else "Imports"
            if action != "export":
                bindings[alias] = (name, component)
            suffix = f" as {alias}" if name != alias else ""
            add(start + offset, "import", alias, f"{verb} {name}{suffix} from {origin}.", component)
        if component and not names:
            add(i, "import", component, f"References the {component} package.", component)

    definitions, starts, functions = set(), {}, set()
    for i, kind, name, start, end, parameters in _definitions(words, lines, pairs):
        definitions.add(i)
        functions.add(name)
        if kind == "function":
            starts[start] = end, name, parameters
        exported = "." not in name and "export" in words[max(0, i - 4):i]
        asynchronous = "async" in words[max(0, i - 2):i] + words[i + 1:i + 3]
        role = "class" if kind == "class" else "method" if "." in name else "function"
        args = "" if kind == "class" or parameters else " with no parameters"
        add(i, kind, name, ("Exported " if exported else "") + ("async " if asynchronous else "") + role + args + ".")
    owners, instances, chain = [], {}, {}

    def step(word, steps):
        value = bindings.get(word, (word, None))[0]
        if value in {"START", "END"}:
            return value
        if word in functions or word in bindings:
            return word
        return steps.get(word.strip("'\""))

    for i, word in enumerate(words[:len(lines)]):
        while owners and i >= owners[-1][0]:
            owners.pop()
        if i in starts:
            owners.append(starts[i])
        if owners and words[i - 1] in {"const", "let", "var"}:
            owners[-1][2].add(word)
        if i in definitions or words[i + 1] not in {"(", "<"} or not _name(word):
            continue
        opening = i + 1
        if words[opening] == "<":
            close = _seek(words, opening + 1, {">", ";", "{"})
            if words[close] != ">" or words[close + 1] != "(":
                continue
            opening = close + 1
        if opening not in pairs:
            continue
        caller = owners[-1][1] if owners else "Module"
        member = words[i - 1] in {".", "?."}
        receiver = words[i - 2] if member else word
        key = i - 2 if member else i
        if member and receiver == ")":
            component, steps = chain.get(key, (None, None))
        elif (caller, receiver) in instances:
            component, steps = instances[caller, receiver]
        elif owners and receiver in owners[-1][2]:
            continue
        else:
            imported = bindings.get(receiver, (None, None))[1]
            component, steps = instances.get(("Module", receiver), (imported, None))
        operation = word if member else bindings.get(word, (word, None))[0]
        if component == "LangGraph" and operation in {"StateGraph", "MessageGraph"}:
            steps = {}
        if component and (words[key - 1] == "new" or operation in {
                "compile", "createAgent", "createReactAgent", "bindTools", "addNode", "addEdge", "addConditionalEdges", "tool"}):
            chain[pairs[opening]] = component, steps
            var = key - 1
            while var >= 0 and words[var] in {"new", "await"}:
                var -= 1
            if var >= 1 and words[var] == "=" and _name(words[var - 1]):
                instances[caller, words[var - 1]] = component, steps
        if steps is not None and operation in {"addNode", "addEdge", "addConditionalEdges"}:
            first, second = words[opening + 1], words[opening + 3]
            if operation == "addNode":
                name = step(second if words[opening + 2] == "," else first, steps)
                name = name or f"Step {len(steps) + 1}"
                steps[first.strip("'\"")] = name
                add(i, "flow", name, f"Registers {name} in the state graph.", component)
            else:
                a = step(first, steps)
                conditional = operation == "addConditionalEdges"
                options = [second]
                if conditional:
                    options = []
                    start = opening + 5
                    if words[opening + 4] == "," and words[start] in {"{", "["} and start in pairs:
                        before = {":"} if words[start] == "{" else {"[", ","}
                        options = [words[n] for n in range(start + 1, min(pairs[start], start + 128))
                                   if words[n - 1] in before and words[n + 1] in {",", "}", "]"}]
                targets = {step(option, steps) for option in options} - {None}
                if a and targets and words[opening + 2] == ",":
                    for b in sorted(targets):
                        detail = f"Possible branch selected by {step(second, steps) or 'a routing function'}." if conditional else "Declared workflow transition."
                        add(i, "flow", f"{a} → {b}", detail, component, (a, b))
                else:
                    add(i, "flow", "Conditional route" if conditional else "Transition",
                        "The scan could not resolve both endpoints.", component)
            continue
        if receiver == "this" and "." in caller:
            target = caller.split(".")[0] + "." + word
        else:
            target = f"{receiver}.{word}" if member and _name(receiver) else word
        if component:
            detail = _ACTIONS.get(operation, f"Calls {operation}") + f" through {component}."
            kind = "tool" if operation in {"ToolNode", "tool", "bindTools"} else "call"
        elif target in functions or not member and word in bindings:
            kind, detail = "call", f"{caller} calls {target}."
        else:
            continue
        add(i, kind, target, detail, component, (caller, target))

    # Summarize only the calls that have concrete evidence in this file.
    call_sites = {}
    methods = {}
    for event in events:
        if event["kind"] in {"call", "tool"}:
            call_sites.setdefault(event["fromName"], {})[event["toName"]] = None
        elif event["kind"] == "function" and "." in event["label"]:
            name, method = event["label"].split(".", 1)
            methods.setdefault(name, []).append(method)
    for event in events:
        if event["kind"] in {"class", "function"}:
            is_class = event["kind"] == "class"
            names = list((methods if is_class else call_sites).get(event["label"], ()))[:3]
            event["detail"] = event["detail"].capitalize()
            if names:
                event["detail"] += (" Defines " if is_class else " Calls ") + ", ".join(names) + "."

    # Keep graph transitions and actual calls ahead of long lists of imports.
    ranked = {"flow": 0, "tool": 0, "call": 1, "function": 2, "class": 2, "import": 3}
    selected = sorted(events, key=lambda e: (ranked[e["kind"]], not e.get("component")))[:_LIMIT]
    return sorted(selected, key=lambda e: e["line"]), modules


def analyze(text: str) -> list[dict]:
    return analyze_module(text)[0]
