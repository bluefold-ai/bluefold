"""The window's server: who may ask, what is served, and files that are dropped into it."""

import json
import threading
import urllib.error
import urllib.request
from http.client import HTTPConnection

import pytest

from bluefold import api, paper_reader, papers, reading, server
from bluefold.engine import Problem


@pytest.fixture
def window(place, monkeypatch):
    web = place / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<title>Yoomi</title>")
    (web / "assets/app-1.js").write_text("1")
    (place / "secret.txt").write_text("secret")
    monkeypatch.setattr(server, "WEB", web)
    w = server.Window(0)
    threading.Thread(target=w.serve_forever, daemon=True).start()
    yield w
    w.shutdown()
    w.server_close()


def ask(window, method, path, body=None, key=True, **headers):
    c = HTTPConnection("127.0.0.1", window.server_port, timeout=10)
    given = {"Host": f"127.0.0.1:{window.server_port}", **({"Cookie": f"bluefold_{window.server_port}={window.key}"} if key else {}), **{k.replace("_", "-"): v for k, v in headers.items()}}
    c.request(method, path, body, given)
    r = c.getresponse()
    return r.status, r.read().decode(), r.headers


def call(window, name, key=True, body="{}", **headers):
    code, text, _ = ask(window, "POST", f"/api/{name}", body, key, **{"Content_Type": "application/json", **headers})
    return code, json.loads(text)


def test_update_training_check_is_independent_of_the_open_project(window):
    from bluefold.engine import hold

    assert call(window, "local_training_active") == (200, False)
    with hold.computer("Run A", lambda: True, kind="run", project="project A"):
        assert call(window, "local_training_active") == (200, True)
    with hold.computer("Model", lambda: True, kind="loaded"):
        assert call(window, "local_training_active") == (200, False)
    assert call(window, "local_training_active") == (200, False)


def test_the_key_in_the_address_becomes_a_cookie(window):
    code, _, headers = ask(window, "GET", f"/?key={window.key}", key=False)
    assert code == 303 and headers["Location"] == "/" and "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
    code, text, headers = ask(window, "GET", "/")
    assert code == 200 and "<title>Yoomi" in text
    assert "script-src 'self'" in headers["Content-Security-Policy"] and headers["Cache-Control"] == "no-store" and headers["Referrer-Policy"] == "no-referrer"
    assert ask(window, "GET", "/assets/app-1.js")[2]["Content-Type"].startswith("text/javascript")
    assert ask(window, "GET", "/", key=False)[0] == ask(window, "GET", "/?key=wrong", key=False)[0] == 403


def test_nothing_outside_of_its_folder(window):
    for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/assets/../../secret.txt", "//etc/passwd", "/assets"):
        code, text, _ = ask(window, "GET", path)
        assert code == 404 and "secret" not in text


def test_the_pdf_of_a_paper_is_for_this_window_only(window, place):
    folder = place / "home" / "papers"
    folder.mkdir(parents=True)
    (folder / "2601.00001v1.pdf").write_text("%PDF-1.7")
    (folder / "notes.pdf").write_text("secret")
    code, text, headers = ask(window, "GET", "/papers/2601.00001v1.pdf")
    assert (code, text, headers["Content-Type"], headers["Cache-Control"]) == (200, "%PDF-1.7", "application/pdf", "no-store")
    assert ask(window, "GET", "/papers/2601.00001v1.pdf", key=False)[0] == 403
    for path in ("/papers/2601.00002v1.pdf", "/papers/notes.pdf", "/papers/", "/papers/../../secret.txt", "/papers/%2e%2e/secret.txt"):
        code, text, _ = ask(window, "GET", path)
        assert code == 404 and "secret" not in text
    (window_file := server.WEB / "assets/worker-1.mjs").write_text("1")
    assert ask(window, "GET", "/assets/" + window_file.name)[2]["Content-Type"].startswith("text/javascript")


def test_only_a_saved_figure_is_available_to_this_window(window, monkeypatch):
    id = "2601.00001v1"
    api.save_papers([papers._preview(dict(id=id, abstract="Study", title="Paper"))["ref"]])
    path = f"/paper-figures/{id}/0/0"
    url = path + "?download=1"
    downloads = []
    monkeypatch.setattr(paper_reader, "fetch_figure", lambda id, name: downloads.append(name) or b"<svg/>")
    assert ask(window, "GET", url)[0] == 404
    monkeypatch.setattr(paper_reader, "fetch_text", lambda id: paper_reader._parse(b'<article><p>Study</p><img src="chart.svg"></article>', id))
    api.download_paper(id)
    assert ask(window, "GET", url, key=False)[0] == 403
    assert ask(window, "GET", url, Sec_Fetch_Site="cross-site")[0] == 403
    assert ask(window, "HEAD", url)[0] == 404
    for address in (path, path + "?url=https://example.com", url.replace("/0/0", "/0/1"), url.replace("/0/0", "/0/-1"), url.replace(id, "2601.00002")):
        assert ask(window, "GET", address)[0] == 404
    assert not downloads
    code, data, headers = ask(window, "GET", url)
    assert (code, data, headers["Content-Type"]) == (200, "<svg/>", "image/svg+xml")
    assert "sandbox" in headers["Content-Security-Policy"] and "default-src 'none'" in headers["Content-Security-Policy"]
    assert ask(window, "GET", path)[:2] == (200, data)
    assert downloads == [f"{id}/chart.svg"]


def test_a_picture_of_a_post_is_for_this_window_only(window, place, monkeypatch):
    folder = place / "home" / "posts" / ("a" * 32)
    folder.mkdir(parents=True)
    (folder / "page.html").write_text("secret")
    monkeypatch.setattr(reading.blogs, "picture", lambda url: (b"<svg/>", ".svg") if url == "https://lab.example/a.svg?b=1&c" else (_ for _ in ()).throw(TimeoutError()))
    path = f"/posts/{'a' * 32}?url=https%3A%2F%2Flab.example%2Fa.svg%3Fb%3D1%26c"
    code, text, headers = ask(window, "GET", path + "&again")
    assert (code, text, headers["Content-Type"]) == (200, "<svg/>", "image/svg+xml")
    assert headers["Content-Security-Policy"].startswith("default-src 'none'") and "sandbox" in headers["Content-Security-Policy"]  # no script of an SVG runs, even when it is opened by itself
    assert ask(window, "GET", path, key=False)[0] == 403
    for path in (f"/posts/{'a' * 32}?url=https%3A%2F%2Flab.example%2Fgone.png", f"/posts/{'a' * 32}", f"/posts/{'b' * 32}?url=https%3A%2F%2Flab.example%2Fa.svg", "/posts/", "/posts/../secret.txt", f"/posts/{'a' * 32}/page.html"):
        code, text, _ = ask(window, "GET", path)
        assert code == 404 and "secret" not in text


def test_other_pages_and_other_names_are_refused(window):
    assert call(window, "version") == (200, api.version())
    assert call(window, "version", key=False)[0] == 403
    for headers in (dict(Origin="https://example.com"), dict(Sec_Fetch_Site="cross-site"), dict(Sec_Fetch_Site="same-site"), dict(Host="example.com"), dict(Origin="null")):
        assert call(window, "version", **headers)[0] == 403, headers
    assert ask(window, "GET", "/", Host="example.com:80")[0] == 403
    # A plain form of another page can only send these kinds, and gets nowhere.
    assert call(window, "version", Content_Type="text/plain")[0] == 404
    assert call(window, "version", Origin=f"http://127.0.0.1:{window.server_port}")[0] == 200


def test_calls_and_what_goes_wrong(window, place):
    assert call(window, "runs", body=json.dumps(dict(project=str(place)))) == (200, [])
    for name in ("Problem", "tempfile", "_agents", "practice_text", "nothing", ""):
        assert call(window, name)[0] == 404
    code, said = call(window, "run", body=json.dumps(dict(project=str(place), run="run-0009")))
    assert code == 400 and said["code"] == "not_found" and "run-0009" in said["error"]
    assert call(window, "run", body="{}")[1]["code"] == "bad_input" and call(window, "run", body="no json")[1]["code"] == "bad_input"


def test_preferences_require_the_local_window_cookie(window):
    change = json.dumps({"changes": {"codeFont": "menlo"}})
    assert call(window, "set_client_preferences", key=False, body=change)[0] == 403
    assert call(window, "client_preferences") == (200, {})
    assert call(window, "set_client_preferences", body=change) == (200, {"codeFont": "menlo"})
    assert call(window, "client_preferences") == (200, {"codeFont": "menlo"})
    assert call(window, "set_client_preferences", body='{"changes":{"fontSize":true}}')[0] == 400
    assert call(window, "set_client_preferences", body='{"changes":{"codeFont":null}}') == (200, {})


def test_a_file_is_copied_into_the_project(window, place):
    project = place / "p"
    api.open_project(str(project))
    where = f"/upload?project={urllib.request.quote(str(project))}&name="
    code, text, _ = ask(window, "POST", where + urllib.request.quote("../My data.jsonl"), b'{"a": 1}\n')
    said = json.loads(text)
    assert code == 200 and said["path"].startswith(str(project / "uploads")) and said["path"].endswith("/My-data.jsonl") and open(said["path"]).read() == '{"a": 1}\n'
    assert ask(window, "POST", where + "x", b"x", key=False)[0] == 403
    code, text, _ = ask(window, "POST", "/upload?project=/tmp&name=x", b"x")
    assert code == 400 and "Open the project first" in text
    code, text, _ = ask(window, "POST", where + "x", b"", Content_Length=str(server.LARGEST + 1))
    assert code == 400 and "too large" in text
    assert len(list((project / "uploads").iterdir())) == 1


def test_a_second_start_finds_the_first(window, place, monkeypatch, capsys):
    mark = place / "home/window.json"
    mark.parent.mkdir(exist_ok=True)
    mark.write_text(json.dumps(dict(port=window.server_port, key=window.key, pid=1)))
    assert server.running() == f"http://127.0.0.1:{window.server_port}/?key={window.key}"
    server.serve(browser=False)
    assert "already open" in capsys.readouterr().out
    mark.write_text(json.dumps(dict(port=window.server_port, key="other", pid=1)))
    assert server.running() is None
    with pytest.raises(Problem, match="already in use"):
        server.serve(port=window.server_port, browser=False)
    monkeypatch.setattr(server, "WEB", place / "nothing")
    with pytest.raises(Problem, match="files are missing"):
        server.serve(browser=False)


def test_the_opened_window_asks_nobody_else(window):
    """No address of anybody else in what the server itself sends."""
    text = ask(window, "GET", "/")[1] + server.RULES
    assert "http://" not in text and "https://" not in text
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(f"http://127.0.0.1:{window.server_port}/")


def test_desktop_review_allows_two_json_escaped_files_within_individual_limits(window):
    row = json.dumps(dict(id="1", prompt="q", expected="x", response="x"))
    data = "\t" * (5 * 1024**2) + row
    body = json.dumps(dict(baseline=data, candidate=data + "\n"))
    assert len(body) > 20_000_000
    code, review = call(window, "compare_versions", body=body)
    assert code == 200 and review["report"]["exitCode"] == 0


def test_auto_route_rechecks_the_only_approved_recipient(window, monkeypatch):
    from bluefold import choices

    from .test_agent_routing import A, B, cache, rule

    sent = []
    monkeypatch.setattr(api, "test_agent", lambda **kw: sent.append(kw) or {"ok": True})
    request = json.dumps(dict(agent="claude", model="a", effort=None, _route="analysis", _account="default"))
    rules = [rule(A, 0.02), rule(B, 0.001)]
    api.set_agent_routing(rules, True)
    assert call(window, "test_agent", body=request) == (200, {"ok": True})
    api.set_agent_routing(rules, False)
    assert call(window, "test_agent", body=request)[0] == 400
    api.set_agent_routing(rules, True, max_cost_usd=0.01)
    assert call(window, "test_agent", body=request)[0] == 400
    api.set_agent_routing(rules, True)
    cache(A, [choices.window("Daily", 100)])
    assert call(window, "test_agent", body=request)[0] == 400
    assert sent == [dict(agent="claude", model="a", effort=None)]
