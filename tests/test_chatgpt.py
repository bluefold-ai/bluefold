import base64
import hashlib
import io
import json
import time
from email.message import Message
from urllib.error import HTTPError
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import ProxyHandler, build_opener

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from bluefold import api, chatgpt
from bluefold.engine import Problem


def until(read):
    for _ in range(300):
        if result := read():
            return result
        time.sleep(0.01)
    pytest.fail("Sign-in did not finish")


@pytest.fixture
def provider(place, monkeypatch):
    private = rsa.generate_private_key(65537, 2048)
    public = jwt.algorithms.RSAAlgorithm.to_jwk(private.public_key(), as_dict=True)
    signing_key = jwt.PyJWK.from_dict(jwt.algorithms.RSAAlgorithm.to_jwk(private, as_dict=True))
    service = dict(urls=[], calls=[], scope=chatgpt.SCOPES)
    monkeypatch.setattr(chatgpt, "_login", None)
    monkeypatch.setattr(chatgpt.webbrowser, "open", lambda url: service["urls"].append(dict(parse_qsl(urlsplit(url).query))) or True)

    def endpoint(url, form=None, bearer=None, body=None, **kwargs):
        service["calls"].append(url)
        if url.endswith("/token"):
            args = service["urls"][-1]
            assert form["client_id"] == "oaiapp_test"
            assert form["resource"] == chatgpt.API
            if form["grant_type"] == "authorization_code":
                assert form["redirect_uri"] == args["redirect_uri"]
                digest = hashlib.sha256(form["code_verifier"].encode()).digest()
                assert base64.urlsafe_b64encode(digest).decode().rstrip("=") == args["code_challenge"]
            else:
                assert form["refresh_token"] == "private-refresh"
            now = int(time.time())
            identity = jwt.encode(dict(iss=chatgpt.AUTH, sub=service.get("subject", "test"), aud=form["client_id"], exp=now+600, iat=now,
                                       nonce=service.get("nonce", args["nonce"])), signing_key, algorithm="RS256", headers={"kid":"test"})
            result = dict(token_type="Bearer", scope=service["scope"], access_token="private-access",
                          id_token=identity, refresh_token="private-refresh", expires_in=3600)
        elif url.endswith("jwks.json"):
            result = dict(keys=[dict(public, kid="test")])
        elif url.endswith("/revoke"):
            assert form["token"] == "private-refresh"
            result = {}
        elif url.endswith("/models"):
            assert bearer == "private-access"
            result = dict(models=[dict(slug="one", display_name="One", visibility="list"), dict(slug="two", visibility="hide")])
        else:
            assert url == chatgpt.API + "/responses" and bearer == "private-access"
            assert body["stream"] and not body["store"] and body["model"] == "one"
            frames = [dict(type="response.output_text.delta", delta='{"ready":true}')]
            if not service.get("partial"):
                frames.append(dict(type="response.completed", response=dict(status="completed", usage=dict(input_tokens=8, output_tokens=4))))
            result = "".join("data: "+json.dumps(f)+"\n\n" for f in frames).encode()
        response = io.BytesIO(result if body else json.dumps(result).encode())
        response.headers = Message()
        response.headers["Content-Type"] = "text/event-stream" if body else "application/json"
        response.status = 200
        return response

    monkeypatch.setattr(chatgpt, "_open", endpoint)
    return service


def login(service, account=None):
    index = len(service["urls"])
    assert api.chatgpt_login("start", account)["state"] == "waiting"
    args = until(lambda: len(service["urls"]) > index and service["urls"][index])
    assert args["client_id"] == ("oaiapp_test" if account else chatgpt.DYNAMIC)
    callback = args["redirect_uri"] + "?"
    browser = build_opener(ProxyHandler({}))
    with pytest.raises(HTTPError) as error:
        browser.open(callback+"state=wrong&code=wrong", timeout=3)
    assert error.value.code == 400
    reply = dict(state=args["state"], code="code")
    if not account:
        reply["client_id"] = "oaiapp_test"
    with browser.open(callback+urlencode(reply), timeout=3) as response:
        assert response.status == 200
    return until(lambda: api.chatgpt_login()["state"] != "waiting" and api.chatgpt_login())


def test_account_request_and_reauthorization(provider):
    result = login(provider)
    assert result["state"] == "done", result
    key = result["account"]
    summary = api.agents(key)
    assert summary[0]["modelNames"] == {"one": "One"}
    assert api.agent_choices(key)["usual"] == "one"
    assert "private-" not in json.dumps([result, summary, api.agent_choices(key)])
    assert not any(url.endswith("/responses") for url in provider["calls"])
    data = chatgpt._read()
    data["profiles"][key]["expires"] = 0
    chatgpt._save(data)
    answer = api.test_agent(key, model="one")
    assert answer["answer"] == {"ready": True} and answer["inputTokens"] == 8 and answer["outputTokens"] == 4
    assert sum(url.endswith("/token") for url in provider["calls"]) == 2
    provider["partial"] = True
    with pytest.raises(Problem, match="incomplete"):
        api.test_agent(key)
    assert api.chatgpt_sign_out(key)["revoked"]
    assert "token" not in chatgpt._store().read_text()
    assert not api.agents(key)[0]["signedIn"]
    with pytest.raises(Problem, match="Sign in"):
        api.test_agent(key)
    signed_in = login(provider, key)
    assert signed_in["state"] == "done" and signed_in["account"] == key
    first, second = provider["urls"]
    assert first["ext_agent_host_id"] == second["ext_agent_host_id"]
    assert first["nonce"] != second["nonce"] and "agent_name_hint" not in second


@pytest.mark.parametrize("change", [{"scope": "openid resource.invoke"}, {"nonce": "wrong"}])
def test_invalid_grant(provider, change):
    provider.update(change)
    assert login(provider)["state"] == "failed"
    assert not chatgpt.providers()
    assert not any(url.endswith("/models") for url in provider["calls"])


def test_cancel(provider):
    api.chatgpt_login("start")
    until(lambda: provider["urls"])
    assert api.chatgpt_login("cancel")["state"] == "cancelled"
    assert not provider["calls"]


def test_reconnect_protects_saved_identity(provider):
    key = login(provider)["account"]
    original = chatgpt._read()
    provider["subject"] = "other"
    assert login(provider, key)["state"] == "failed"
    assert chatgpt._read() == original
    assert provider["urls"][-1]["id_token_hint"] == original["profiles"][key]["id_token"]


def test_offline_sign_out(provider, monkeypatch):
    key = login(provider)["account"]

    def offline(*args, **kwargs):
        raise Problem("Offline")

    monkeypatch.setattr(chatgpt, "_open", offline)
    assert not api.chatgpt_sign_out(key)["revoked"]
    assert "token" not in chatgpt._store().read_text()


def test_bad_store_does_not_hide_other_agents(place):
    chatgpt._store().parent.mkdir(parents=True)
    chatgpt._store().write_text("invalid")
    assert api.agents("fixed")[0]["kind"] == "plan"
