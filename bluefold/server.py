"""The window: a web page that only this computer can open.

The server listens on 127.0.0.1. Every start makes a new key, which the browser gets once in the address and keeps as a
cookie. Requests that name another host, or come from another page, are refused.

Under /v1 the same server answers other tools in OpenAI's format, with a key of its own. See endpoint.py.
"""

import contextlib
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import (
    agent_login,
    agent_routing,
    agents,
    api,
    chatgpt,
    endpoint,
    home_stream,
    papers,
    reading,
)
from .engine import Problem
from .engine.files import home, read_json

WEB = Path(__file__).parent / "web"
PORT = 4680
LARGEST = 500_000_000  # one file, in bytes
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".png": "image/png", ".jpg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp", ".avif": "image/avif", ".json": "application/json", ".txt": "text/plain; charset=utf-8"}
RULES = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
CALLS = set(api.__all__) - {"Problem", "practice_text"}


class Window(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, project=None):
        super().__init__(("127.0.0.1", port), Handler)
        self.key, self.project = secrets.token_urlsafe(24), project

    @property
    def address(self):
        return f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "Yoomi", ""

    def log_message(self, *args):
        pass

    def start_reply(self, code, kind, **headers):
        self.send_response(code)
        for name, value in {"Content-Type": kind, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                            "Content-Security-Policy": RULES, "Cross-Origin-Resource-Policy": "same-origin", **{name.replace("_", "-"): value for name, value in headers.items()}}.items():
            self.send_header(name, value)
        self.end_headers()

    def reply(self, code, body=b"", kind="application/json", **headers):
        self.start_reply(code, kind, Content_Length=str(len(body)), **headers)
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, value, code=200):
        self.reply(code, json.dumps(value, ensure_ascii=False).encode())

    def ours(self):
        """Another web page can make a browser send requests here. It cannot make them look like this."""
        hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts) and self.headers.get("Sec-Fetch-Site") in (None, "same-origin", "none")

    def known(self):
        cookies = dict(c.strip().split("=", 1) for c in (self.headers.get("Cookie") or "").split(";") if "=" in c)
        return secrets.compare_digest(cookies.get(f"bluefold_{self.server.server_port}", ""), self.server.key)

    def other_tool(self, work):
        """A request to /v1, from a program. A web page never gets here: it cannot leave out where it comes from."""
        if self.headers.get("Host") not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}") or self.headers.get("Origin"):
            return self.wrong("Only programs on this computer can ask here", "refused", 403)
        if not secrets.compare_digest((self.headers.get("Authorization") or "").encode(), f"Bearer {endpoint.key()}".encode()):
            return self.wrong("The key is missing or wrong. Print it with: yoomi serve", "wrong_key", 401)
        try:
            return work()
        except Problem as e:
            return self.wrong(str(e), e.code, {"not_found": 404, "busy": 503}.get(e.code, 400))
        except (TypeError, ValueError, KeyError, AttributeError) as e:
            return self.wrong(f"Yoomi did not understand this request ({type(e).__name__}: {e})", "bad_input", 400)
        except Exception as e:  # noqa: BLE001
            return self.wrong(f"Something in Yoomi went wrong ({type(e).__name__}: {e})"[:1500], "tool_failed", 500)

    def wrong(self, text, code, status):
        self.json(dict(error=dict(message=text, type="invalid_request_error" if status < 500 else "server_error", param=None, code=code)), status)

    def complete(self):
        given = json.loads(self.rfile.read(self.length(20_000_000)) or b"{}")
        said = endpoint.complete(given)
        if given.get("stream"):
            return self.reply(200, "".join(endpoint.stream(said)).encode(), "text/event-stream")
        return self.json(said)

    def do_GET(self):
        at = urlsplit(self.path)
        if at.path.startswith("/v1/"):
            return self.other_tool(lambda: self.json(endpoint.models()) if at.path == "/v1/models" else self.wrong(f"Nothing at {at.path}", "not_found", 404))
        if self.headers.get("Host") not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
            return self.reply(403, b"Refused", "text/plain")
        if key := parse_qs(at.query).get("key"):
            if not secrets.compare_digest(key[0], self.server.key):
                return self.reply(403, b"This address is no longer valid. Open the window again with: yoomi", "text/plain")
            return self.reply(303, Location="/", Set_Cookie=f"bluefold_{self.server.server_port}={self.server.key}; Path=/; HttpOnly; SameSite=Strict")
        if not self.known():
            return self.reply(403, b"Open the window from a terminal with: yoomi", "text/plain")
        if at.path.startswith("/papers/"):
            return self.paper(at.path.removeprefix("/papers/").removesuffix(".pdf"))
        if at.path.startswith("/paper-figures/"):
            return self.paper_figure(at.path, parse_qs(at.query))
        if at.path.startswith("/posts/"):
            return self.picture(at.path.removeprefix("/posts/"), parse_qs(at.query).get("url", [""])[0])
        name = at.path.lstrip("/") or "index.html"
        file = (WEB / name).resolve()
        if not file.is_relative_to(WEB.resolve()) or not file.is_file():
            return self.reply(404, b"Not found", "text/plain")
        lasting = {"Cache-Control": "private, max-age=31536000, immutable"} if name.startswith("assets/") else {}
        self.reply(200, file.read_bytes(), KINDS.get(file.suffix, "application/octet-stream"), **lasting)

    def paper(self, id):
        """The PDF of a saved paper, for the reader in the window."""
        try:
            self.reply(200, papers.pdf(id).read_bytes(), "application/pdf")
        except (Problem, OSError):
            self.reply(404, b"Not found", "text/plain")

    def paper_figure(self, path, query):
        if not self.ours():
            return self.reply(403, b"Refused", "text/plain")
        match = re.fullmatch(r"/paper-figures/([0-9.v]{1,40})/([0-9]{1,3})/([0-9]{1,3})", path)
        if not match:
            return self.reply(404, b"Not found", "text/plain")
        try:
            data, mime = papers.figure(match[1], int(match[2]), int(match[3]),
                                       download=self.command == "GET" and query.get("download") == ["1"], retry=query.get("retry") == ["1"])
            self.reply(200, data, mime, Content_Security_Policy="default-src 'none'; style-src 'unsafe-inline'; sandbox")
        except (Problem, OSError):
            self.reply(404, b"Not found", "text/plain")

    def picture(self, id, url):
        """A picture in a post, for the reader in the window. An SVG is a document too, so it may do nothing at all."""
        try:
            file = reading.picture(id, url)
            self.reply(200, file.read_bytes(), KINDS[file.suffix], Content_Security_Policy="default-src 'none'; style-src 'unsafe-inline'; sandbox")
        except (Problem, OSError):
            self.reply(404, b"Not found", "text/plain")

    do_HEAD = do_GET

    def do_POST(self):
        self.close_connection = True  # an answer may come before the whole request was read
        if (path := urlsplit(self.path).path).startswith("/v1/"):
            return self.other_tool(self.complete if path == "/v1/chat/completions" else lambda: self.wrong(f"Nothing at {path}", "not_found", 404))
        if not self.ours() or not self.known():
            return self.json(dict(error="Open the window again with: yoomi", code="refused", detail=None, link=None), 403)
        at = urlsplit(self.path)
        try:
            if at.path == "/upload":
                return self.json(self.upload(parse_qs(at.query)))
            name = at.path.removeprefix("/api/")
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json" or name not in CALLS:
                return self.json(dict(error=f"No call named {name}", code="not_found", detail=None, link=None), 404)
            # Two 8 MiB JSONL inputs may double in size when JSON-escaped.
            limit = 34 * 1024**2 if name == "compare_versions" else 20_000_000
            given = json.loads(self.rfile.read(self.length(limit)) or b"{}")
            if isinstance(given, dict) and "_route" in given:
                agent_routing.verify_selection(given, given.pop("_route"))
            if isinstance(given, dict) and "_account" in given:
                # A stale window must never send an approved prompt to a different login.
                with agents.account_scope(given.get("agent"), expected=given.pop("_account")):
                    return self.dispatch(name, given)
            self.dispatch(name, given)
        except Problem as e:
            self.json(e.as_dict(), 400)
        except (TypeError, ValueError, KeyError) as e:
            self.json(dict(error="Yoomi did not understand this request", code="bad_input", detail=f"{type(e).__name__}: {e}", link=None), 400)
        except Exception as e:  # noqa: BLE001 - the person in front of the window has to see something
            self.json(dict(error=f"Something in Yoomi went wrong ({type(e).__name__})", code="tool_failed", detail=str(e)[:1500], link=None), 500)

    def dispatch(self, name, given):
        if name not in ("ask_home_agent", "train_agent_classifier", "review_project") or self.headers.get("Accept") != "application/x-ndjson":
            return self.json(getattr(api, name)(**given))

        # Each frame travels on the original approved POST. No public subscription
        # ID, extra prompts, or stored partial answers. A closed view must not cause
        # a second invocation or prevent saving a completed turn.
        self.start_reply(200, "application/x-ndjson", Transfer_Encoding="chunked")
        connected = True

        def emit(frame):
            nonlocal connected
            if not connected:
                return
            data = json.dumps(frame, allow_nan=False).encode() + b"\n"
            try:
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
            except OSError:
                connected = False

        try:
            with home_stream.window(emit):
                result = getattr(api, name)(**given)
            emit({"type": "result", "value": result})
        except Problem as error:
            emit({"type": "error", "value": error.as_dict()})
        except (TypeError, ValueError, KeyError):
            emit({"type": "error", "value": Problem("Yoomi did not understand this request").as_dict()})
        except Exception:  # noqa: BLE001 - keep internal details and provider data out of the stream
            emit({"type": "error", "value": Problem("Yoomi could not finish the response.", "tool_failed").as_dict()})
        if connected:
            with contextlib.suppress(OSError):
                self.wfile.write(b"0\r\n\r\n")

    def length(self, most):
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 <= size <= most:
            raise Problem(f"The file is too large. At most {most // 1_000_000} MB")
        return size

    def upload(self, query):
        """One chosen file, copied into the project, because a browser does not say where a file lies."""
        project = Path(query["project"][0])
        if str(project) not in {p["folder"] for p in api.projects()}:
            raise Problem("Open the project first", "not_found")
        name = re.sub(r"[^\w.-]+", "-", Path(query["name"][0]).name).strip("-.") or "file"
        left = self.length(LARGEST)
        target = project / "uploads" / uuid.uuid4().hex[:8] / name
        target.parent.mkdir(parents=True)
        try:
            with target.open("wb") as out:
                while left:
                    part = self.rfile.read(min(left, 1 << 20))
                    if not part:
                        raise Problem("The file did not arrive whole. Choose it again")
                    out.write(part)
                    left -= len(part)
        except BaseException:
            shutil.rmtree(target.parent, ignore_errors=True)
            raise
        target.chmod(0o600)
        return dict(path=str(target), name=query["name"][0])


def running():
    """The address of a window server that is already there, or None."""
    with contextlib.suppress(OSError, ValueError):
        mark = read_json(home() / "window.json")
        if not isinstance(mark, dict) or not isinstance(mark.get("port"), int) or not 0 < mark["port"] < 65536:
            return None
        if not isinstance(mark.get("key"), str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,64}", mark["key"]):
            return None
        ask = urllib.request.Request(f"http://127.0.0.1:{mark['port']}/api/version", b"{}", {"Content-Type": "application/json", "Cookie": f"bluefold_{mark['port']}={mark['key']}"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(ask, timeout=3) as answer:
            if json.loads(answer.read()) == api.version():
                return f"http://127.0.0.1:{mark['port']}/?key={mark['key']}"
    return None


def serve(project=None, port=None, browser=True, tools=False, *, desktop=None):
    """Open the window, and stay until Ctrl+C. Runs go on without it. `tools` prints what other tools need to question the runs, or the run it names."""
    at = api.open_project(project)  # without one: this folder, if it holds runs
    help = lambda: print(endpoint.told(at and at["folder"], tools if isinstance(tools, str) else None), flush=True)  # noqa: E731
    if found := running():
        if desktop:
            return desktop(found, None)
        if tools:
            return help()
        print("The window is already open. " + ("Opening it again" if browser else f"Its address: {found}"), flush=True)
        return webbrowser.open(found) if browser else None
    if not (WEB / "index.html").is_file():
        raise Problem("The window's files are missing. Install Yoomi again", "tool_failed")
    try:
        window = Window(PORT if port is None else port)
    except OSError:
        if port is not None:
            raise Problem(f"Port {port} is already in use", "busy") from None
        window = Window(0)
    mark = home() / "window.json"
    mark.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=mark.parent, delete=False) as f:  # made readable for this user only
        json.dump(dict(port=window.server_port, key=window.key, pid=os.getpid()), f)
    os.replace(f.name, mark)
    address = f"{window.address}/?key={window.key}"
    if desktop:
        desktop(address, window)
    elif tools:
        help()
        print("\nAnswering until Ctrl+C.", flush=True)
    else:
        print(f"Yoomi is open at {address}\nClose it with Ctrl+C. Runs go on without it.", flush=True)
    if browser:
        threading.Timer(0.3, webbrowser.open, [address]).start()
    try:
        window.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed. Runs go on.", file=sys.stderr)
    finally:
        window.server_close()
        chatgpt.login("cancel")
        agent_login.shutdown()
        if (read_json(mark) or {}).get("key") == window.key:
            mark.unlink(missing_ok=True)
