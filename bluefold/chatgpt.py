"""Local ChatGPT plan connections. Only public account summaries cross the window API."""

import base64
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import webbrowser
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

from .engine import Problem
from .engine.files import home, locked

AUTH = "https://auth.openai.com"
API = "https://api.openai.com/v1"
USAGE = "https://chatgpt.com/settings/usage"
DYNAMIC = "dynamic_agent_client"
DIRECT = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + DIRECT
_GATE = threading.Lock()
_login = None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _open(url, *, form=None, bearer=None, body=None, timeout=20):
    headers = {}
    data = None
    if form is not None:
        data = urlencode(form).encode()
    if bearer:
        headers["Authorization"] = "Bearer " + bearer
    if body is not None:
        headers.update({"Content-Type": "application/json", "Accept": "text/event-stream"})
        data = json.dumps(body).encode()
    try:
        return urllib.request.build_opener(_NoRedirect()).open(urllib.request.Request(url, data, headers), timeout=timeout)
    except urllib.error.HTTPError as e:
        e.close()
        if e.code == 429:
            raise Problem("ChatGPT usage limit reached. Review your plan limits.", "agent_limit", link=USAGE) from None
        if e.code in (401, 403) or e.code == 400 and form:
            raise Problem("Check plan access and sign in again in Agents.", "agent_signed_out") from None
        raise Problem(f"OpenAI returned HTTP {e.code}.", "agent_network") from None
    except (OSError, ValueError, HTTPException):
        raise Problem("Could not reach OpenAI. Check your connection.", "agent_network") from None


def _json(path, **kwargs):
    try:
        with _open(path, **kwargs) as response:
            value = json.loads(response.read(2_000_001))
            if isinstance(value, dict):
                return value
    except (ValueError, OSError, HTTPException, RecursionError):
        pass
    raise Problem("OpenAI returned an invalid response.", "agent_reply")


def _store():
    folder = home() / ".chatgpt"
    if folder.is_symlink():
        raise Problem("Use a private ChatGPT account directory.")
    return folder / "accounts.json"


def _read():
    path = _store()
    if path.is_symlink():
        raise Problem("Use a private ChatGPT account file.")
    try:
        data = json.loads(path.read_bytes())
        rows = data.get("profiles") if isinstance(data, dict) else None
        if not isinstance(rows, dict) or any(
            not re.fullmatch(r"chatgpt-[a-f0-9]{16}", k) or not isinstance(r, dict)
            or not isinstance(r.get("models"), dict) or not isinstance(r.get("label"), str)
            for k, r in rows.items()
        ):
            raise ValueError
        return data
    except FileNotFoundError:
        return {"profiles": {}}
    except (OSError, ValueError, RecursionError):
        raise Problem("Cannot read the local ChatGPT accounts.") from None


def _save(data):
    path = _store()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":
        path.parent.chmod(0o700)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp as f:
            json.dump(data, f, allow_nan=False)
        os.replace(tmp.name, path)
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


def _profile(data, key):
    if isinstance(key, str) and key in data["profiles"]:
        return data["profiles"][key]
    raise Problem("Choose a saved ChatGPT account.")


def providers():
    try:
        rows = _read()["profiles"]
    except Problem:
        return {}
    return {key: dict(name="ChatGPT · " + key[-4:], account=row["label"], maker="OpenAI", chatgpt=True, address=API,
                      link=USAGE, models=row["models"], connected="access_token" in row)
            for key, row in rows.items()}


def _verify(token, client, nonce):
    import jwt

    keys = jwt.PyJWKSet.from_dict(_json(AUTH + "/.well-known/jwks.json"))
    key = keys[jwt.get_unverified_header(token)["kid"]]
    claims = jwt.decode(token, key, algorithms=["RS256"], audience=client, issuer=AUTH,
                        options={"require": ["sub", "exp", "iat", "nonce"]})
    if not claims["sub"] or claims["nonce"] != nonce or claims.get("azp", client) != client:
        raise Problem("ChatGPT identity did not match this request.")
    return claims


def _grant(form, previous=None):
    result = _json(AUTH + "/api/accounts/oauth/token", form={**form, "resource": API})
    scopes = result.get("scope", previous and previous["scope"])
    refresh = result.get("refresh_token") or (previous and previous["refresh_token"])
    access = result.get("access_token")
    ttl = result.get("expires_in")
    if not isinstance(scopes, str) or DIRECT not in scopes.split() or "resource.invoke" not in scopes.split():
        raise Problem("Enable ChatGPT plan usage during sign-in to use this connection.", "agent_signed_out")
    if (str(result.get("token_type")).lower() != "bearer" or not isinstance(access, str) or not access
            or not isinstance(refresh, str) or not refresh or type(ttl) is not int or ttl <= 0):
        raise Problem("Incomplete ChatGPT credentials. Sign in again.", "agent_signed_out")
    return dict(access_token=access, refresh_token=refresh, scope=scopes, expires=time.time()+ttl), result.get("id_token")


def _catalog(token):
    rows = _json(API + "/models", bearer=token).get("models")
    if not isinstance(rows, list):
        raise Problem("ChatGPT model list unavailable.")
    return {r["slug"]: r.get("display_name") or r["slug"] for r in rows
            if isinstance(r, dict) and r.get("visibility") == "list" and isinstance(r.get("slug"), str) and r["slug"]}


def access(key, refresh_models=False):
    with locked(home() / ".chatgpt.lock"):
        data = _read()
        row = _profile(data, key)
        if not row.get("access_token") or not {DIRECT, "resource.invoke"}.issubset(row["scope"].split()):
            raise Problem("Sign in to ChatGPT in Agents.", "agent_signed_out")
        if row["expires"] <= time.time() + 90:
            grant, _ = _grant(dict(grant_type="refresh_token", client_id=row["client"], refresh_token=row["refresh_token"]), row)
            row.update(grant)
            _save(data)
        if refresh_models:
            row["models"] = _catalog(row["access_token"])
            _save(data)
        return row["access_token"], row["models"]


def sign_out(key):
    with _GATE, locked(home() / ".chatgpt.lock"):
        if _login and _login.state == "waiting":
            raise Problem("Finish or cancel ChatGPT sign-in first.")
        data = _read()
        row = _profile(data, key)
        revoked = False
        for delay in (0, 0.4):
            if not row.get("refresh_token"):
                break
            time.sleep(delay)
            try:
                with _open(AUTH + "/api/accounts/oauth/revoke", timeout=6, form=dict(
                        token=row["refresh_token"], token_type_hint="refresh_token", client_id=row["client"])) as response:
                    revoked = response.status == 200
                    if revoked:
                        break
            except Problem:
                pass
        data["profiles"][key] = dict(client=row["client"], subject=row["subject"], label=row["label"], models={})
        _save(data)
        return dict(revoked=revoked)


class _Callback(BaseHTTPRequestHandler):
    timeout = 3

    def log_message(self, *args):
        pass

    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path != "/auth/callback" or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(404)
        fields = parse_qs(parsed.query, keep_blank_values=True)
        if fields.get("state") != [self.server.expected] or any(len(v) != 1 for v in fields.values()):
            return self.send_error(400)
        self.server.result = {k: v[0] for k, v in fields.items()}
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(b"Return to Yoomi to check sign-in. You can close this tab.")


class _Attempt:
    def __init__(self, account):
        self.account = account
        self.state = "waiting"
        self.message = "Finish signing in to ChatGPT in your browser."

    def view(self):
        return dict(state=self.state, message=self.message, account=self.account)

    def run(self):
        try:
            self.authorize()
            return
        except Problem as e:
            message = str(e)
        except Exception:
            message = "Could not verify ChatGPT sign-in. Try again."
        with _GATE:
            if self.state == "waiting":
                self.state, self.message = "failed", message

    def authorize(self):
        with locked(home() / ".chatgpt.lock"):
            data = _read()
            if "host" not in data:
                data["host"] = uuid.uuid4().urn
                _save(data)
            old = _profile(data, self.account) if self.account is not None else None
        verifier, state, nonce = (secrets.token_urlsafe(48) for _ in range(3))
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        with HTTPServer(("127.0.0.1", 0), _Callback) as server:
            server.timeout, server.expected, server.result = 0.4, state, None
            callback = f"http://127.0.0.1:{server.server_port}/auth/callback"
            args = dict(client_id=old["client"] if old else DYNAMIC, ext_agent_host_id=data["host"], response_type="code",
                        redirect_uri=callback, scope=SCOPES, resource=API, state=state, nonce=nonce,
                        code_challenge_method="S256", code_challenge=challenge)
            if not old:
                args["agent_name_hint"] = "Yoomi"
            elif old.get("id_token"):
                args["id_token_hint"] = old["id_token"]
            if self.state != "waiting":
                return
            if not webbrowser.open(AUTH + "/api/accounts/authorize?" + urlencode(args)):
                raise Problem("Could not open your system browser.")
            end = time.monotonic()+300
            while server.result is None:
                if self.state != "waiting":
                    return
                if time.monotonic() >= end:
                    raise Problem("ChatGPT sign-in timed out. Try again.")
                server.handle_request()
            reply = server.result
        if self.state != "waiting":
            return
        if "error" in reply or not reply.get("code"):
            raise Problem("ChatGPT sign-in was declined or cancelled.")
        client = reply.get("client_id", old["client"] if old else "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", client) or client == DYNAMIC or old and client != old["client"]:
            raise Problem("ChatGPT registration did not match. Try again.")
        grant, identity = _grant(dict(client_id=client, code=reply["code"], code_verifier=verifier,
                                      redirect_uri=callback, grant_type="authorization_code"))
        claims = _verify(identity, client, nonce)
        if old and claims["sub"] != old["subject"]:
            raise Problem("Choose the same ChatGPT account or add a new connection.")
        if self.state != "waiting":
            return
        catalog = _catalog(grant["access_token"])
        with _GATE, locked(home() / ".chatgpt.lock"):
            if self.state != "waiting":
                return
            current = _read()
            profiles = current["profiles"]
            key = next((k for k, r in profiles.items() if r["client"] == client), None)
            if key and profiles[key]["subject"] != claims["sub"]:
                raise Problem("ChatGPT account mismatch.")
            key = key or "chatgpt-" + uuid.uuid4().hex[:16]
            label = (claims.get("email") or "Account") + " · " + key[-4:]
            profiles[key] = dict(**grant, client=client, subject=claims["sub"], id_token=identity, label=label, models=catalog)
            _save(current)
            self.account, self.state = key, "done"
            self.message = "Connected. Select ChatGPT for your next request." if catalog else "Connected. No eligible models found."


def login(action="status", account=None):
    global _login
    with _GATE:
        if action == "start":
            if _login and _login.state == "waiting":
                raise Problem("ChatGPT sign-in is already in progress.")
            if account is not None:
                _profile(_read(), account)
            _login = _Attempt(account)
            threading.Thread(target=_login.run, daemon=True).start()
        elif action == "cancel" and _login and _login.state == "waiting":
            _login.state, _login.message = "cancelled", "ChatGPT sign-in cancelled."
        elif action not in ("status", "cancel"):
            raise Problem("Unknown sign-in action.")
        return _login.view() if _login else dict(state="idle", message="", account=None)


def ask(key, prompt, schema, model, check, seconds, role, stream, images):
    from . import model_stream
    from .agents import with_schema

    check()
    token, catalog = access(key)
    model = model or next(iter(catalog), None)
    if model not in catalog:
        raise Problem("Select a model available on this ChatGPT account.", "agent_missing")
    content = [dict(type="input_text", text=with_schema(prompt, schema, role=False))]
    for image in images or ():
        content.append(dict(type="input_image", image_url=f"data:{image['kind']};base64,{image['content']}"))
    body = dict(model=model, input=[dict(role="user", content=content)], store=False, stream=True,
                instructions=role or "Return the requested JSON object.")
    check()
    try:
        result = model_stream.receive(lambda: _open(API + "/responses", bearer=token, body=body, timeout=seconds),
                                      "responses", token, stream or (lambda _: None), check, seconds)
    except (OSError, HTTPException):
        raise Problem("ChatGPT response interrupted. Check your connection.", "agent_network") from None
    return *result, model
