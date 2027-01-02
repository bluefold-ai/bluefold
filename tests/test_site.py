"""Check the public website's demos, metadata and links against the project."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from bluefold import api


def test_homepage_router_replays_the_published_cpu_example():
    from examples.improvement import custom

    home = (Path(__file__).resolve().parents[1] / "site/index.html").read_text(encoding="utf-8")
    for limit, loader in [(3, None), (6, custom.small_check), (9, custom.large_check)]:
        report = custom.experiment(limit, loader)
        verdict = home.split(f'<p data-limit="{limit}">', 1)[1].split("</p>", 1)[0]
        for stats in [report["baseline"], *(t["metrics"] for t in report["history"])]:
            line = home.split(f'data-work="{stats["maxComparisons"]}"', 1)[1].split("</div>", 1)[0]
            assert f'--hits:{stats["correct"]}"' in line
            assert f'{stats["correct"]}/{stats["total"]}</strong>' in line
        if loader is None:
            assert report["decision"] == "keep_baseline" and "Keep the baseline" in verdict
        else:
            check = report["validation"]
            before, after = check["baseline"], check["metrics"]
            assert report["decision"] == "review"
            assert f'Review the {after["maxComparisons"]}-example router' in verdict
            assert f'{before["correct"]}/{before["total"]} to {after["correct"]}/{after["total"]}' in verdict


@pytest.mark.skipif(not shutil.which("node"), reason="The website demo runs in JavaScript")
def test_site_refund_sample(place):
    script = """
        globalThis.window = {}
        require("./sample.js")
        const { cases, score } = window.bluefoldSample
        console.log(JSON.stringify({ cases, scores: [score(), score(2000), score(2749), score(2750), score(3000)] }))
    """
    site = Path(__file__).resolve().parents[1] / "site"
    demo = json.loads(subprocess.check_output(["node", "-e", script], cwd=site, timeout=10))

    api.example_traces(place)
    rows = api.compare_traces(place, "1.7", "1.8")
    assert len(rows) == 8
    for case, row in zip(demo["cases"], rows, strict=True):
        assert case["name"] == row["name"]
        for side in ("before", "after"):
            trace = api.trace(place, row[side]["id"])
            assert case["expected"] == trace["expected"]
            assert case[side] == trace["actual"]
            assert case["ms"] == trace["durationMs"]
            assert case["tokens"] == trace["inputTokens"] + trace["outputTokens"]

    for limit, score in zip((None, 2000, 2749, 2750, 3000), demo["scores"], strict=True):
        report = api.agent_scorecard(place, "1.7", "1.8", deadline_ms=limit)
        # The demo counts changes within the selected deadline, including late answers as failures.
        outcomes = [(r["before"]["budget"], r["after"]["budget"]) for r in report["rows"]]
        assert score == {
            "before": report["before"]["withinBudget"],
            "after": report["after"]["withinBudget"],
            "fixed": outcomes.count(("fail", "pass")),
            "regressed": outcomes.count(("pass", "fail")),
        }
        # Pin the inclusive deadline even if both implementations change together.
        if limit == 2749:
            assert score == {"before": 4, "after": 4, "fixed": 1, "regressed": 1}
        elif limit == 2750:
            assert score == {"before": 6, "after": 7, "fixed": 2, "regressed": 1}


@pytest.mark.skipif(not shutil.which("node"), reason="The website demo runs in JavaScript")
@pytest.mark.parametrize("policy", ["retry", "unknown"])
def test_site_stability(place, policy):
    script = """
        globalThis.window = {}
        require("./stability.js")
        console.log(JSON.stringify(window.bluefoldStability))
    """
    site = Path(__file__).resolve().parents[1] / "site"
    demo = json.loads(subprocess.check_output(["node", "-e", script], cwd=site, timeout=10))

    api.example_traces(place)
    source = next(t for t in api.traces(place) if t["version"] == "1.7" and t["name"] == "RF-018")
    job = api.try_refund_fix(place, source["id"], source["revision"], policy)
    rows = api.workflow_stability(place, job["version"])["rows"]
    report = api.decision_report(place, "1.7", job["version"], plan_id=source["id"])
    assert demo[policy] == {
        "status": report["status"],
        "rows": [{"name": r["name"], "outcomes": r["outcomes"]} for r in sorted(rows, key=lambda r: r["name"])],
        "markdown": report["markdown"],
    }


def test_site_release_links():
    """Keep the static downloads in sync with the desktop version and the README."""
    import re

    root = Path(__file__).resolve().parents[1]
    version = json.loads((root / "desktop/package.json").read_text())["version"]
    html = (root / "site/index.html").read_text(encoding="utf-8")
    base = f"https://github.com/yoomi-labs/yoomi/releases/download/v{version}/"
    links = set(re.findall(r'href="([^"]+/releases/download/[^"]+)"', html))
    expected = {base + "SHA256SUMS"}
    brand = "Bluefold" if version in ("0.2.3", "0.2.4") else "Yoomi"
    for suffix in ("mac-arm64.dmg", "mac-x64.dmg", "win-x64.exe", "linux-x64.AppImage", "linux-x64.deb"):
        expected.add(base + f"{brand}-{version}-{suffix}")
    assert links == expected
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert all(link in readme for link in links)
    assert f"Desktop release · {version}" in html
    feed = json.loads((root / "site/updates.json").read_text())
    assert feed["desktop"] == version
    app = feed["version"]
    notes = f"https://github.com/yoomi-labs/yoomi/releases/tag/v{app}"
    assert f'href="{notes}">New in {app} ' in html
    assert f'href="{notes}">Release notes ' in html
    assert f"[Release notes]({notes})" in readme


def test_inference_recording_and_local_experiment():
    """Flag recordings that need a retake if the offline workload changes."""
    from statistics import median

    root = Path(__file__).resolve().parents[1]
    home = (root / "site/index.html").read_text(encoding="utf-8")
    sweep = api.benchmark_example({"goal": "goodput"}, refine=True)["optimization"]
    assert sweep["recommendation"] == {"level": 3, "side": "before"}
    loads = {row["level"]: row["summary"] for row in sweep["levels"]}
    refund = api.benchmark_example(case=0, level=4)
    assert refund["before"]["status"] == "passed" and refund["after"]["status"] == "failed"
    for page in (home, (root / "README.md").read_text(encoding="utf-8")):
        assert f'{refund["before"]["elapsedMs"]} ms to {refund["after"]["elapsedMs"]} ms' in page
        for side in ("before", "after"):
            assert refund[side]["response"] in page
    assert loads[4]["before"]["latePasses"] == 2
    assert loads[4]["after"]["passed"] == 7
    assert loads[3]["before"]["inBudgetPasses"] == 8
    rates = [loads[n]["before"]["goodputPerSecond"] for n in (2, 3)]
    assert f"{rates[0]:.2f} to {rates[1]:.2f}" in home
    assert f'{loads[4]["after"]["requestsPerSecond"]:.2f} requests per second' in home

    recording = json.loads((root / "examples/inference/prefix-cache/results.json").read_text(encoding="utf-8"))
    rows = recording["rows"]
    assert len(rows) == recording["cases"] == 24
    assert all(row["full_ids"] == row["reuse_ids"] for row in rows)
    for mode in ("full", "reuse"):
        times = [ms for row in rows for ms in row[mode + "_ms"]]
        assert len(times) == recording["rounds"] * len(rows) == 72
        assert median(times) == pytest.approx(recording["summary"][mode + "_median_ms"], abs=.001)
        assert f"{median(times):.1f} ms" in home


def test_homepage_measured_runs():
    """Rescore both downloads offline, then check the numbers and verdicts a visitor sees."""
    import sys

    root = Path(__file__).resolve().parents[1]
    home = (root / "site/index.html").read_text(encoding="utf-8")
    readme = (root / "README.md").read_text(encoding="utf-8")

    def recording(path, script):
        example = root / "examples" / path
        link = f"assets/runs/{example.name}.json"
        download = root / "site" / link
        assert f'href="{link}" download' in home
        assert f"/tree/main/examples/{path}" in home
        assert f"](examples/{path}/)" in readme
        assert download.read_bytes() == (example / "results.json").read_bytes()
        subprocess.run([sys.executable, str(example / script), "--check", str(download)],
                       cwd=root, check=True, timeout=30)
        return json.loads(download.read_text(encoding="utf-8"))

    training = recording("post-training/banking77", "run.py")
    practice = training["practice"]
    advice = json.loads((root / "examples/post-training/banking77/proposal.json").read_text(encoding="utf-8"))
    assert advice["agent"] == "codex" and advice["input"]["source"] == "training"
    assert advice["proposal"]["setting"] == "maxSteps" and advice["proposal"]["value"] == 24
    assert "Codex proposed 24 steps." in home
    assert training["recommendation"]["action"] == "revise"
    assert [(item["key"], item["before"], item["after"]) for item in training["changes"]] == [("maxSteps", 12, 24)]
    assert f'{practice["before"]} <span>→</span> {practice["after"]}</strong> correct out of {practice["total"]}' in home
    assert f'{practice["before"]}/80 → {practice["after"]}/80' in readme
    for outcome, label in (("retained", "still right"), ("fixed", "fixed"),
                           ("regressed", "new errors"), ("failing", "still wrong")):
        assert f'class="{outcome}">{practice[outcome]} {label}' in home
    broken = [row for row in training["cases"] if row["outcome"] == "regressed"]
    assert len(broken) == 7 and all(row["expected"] == "CANCEL" and row["after"] == "REFUND" for row in broken)

    inference = recording("inference/docs-assistant", "bench.py")
    stats = inference["summary"]
    assert inference["chip"] == "Apple M4 Pro" and inference["prefix_tokens"] == 834
    assert inference["rounds"] == 3 and len(inference["rows"]) == stats["same_ids"] == 12
    assert all(row["full_answer"] == row["reuse_answer"] for row in inference["rows"])
    assert stats["full_correct"] == stats["reuse_correct"] == 9
    assert inference["yoomi_regression"]["status"] == "failed"
    before, after = (f'{stats[mode + "_median_ms"]:.1f}' for mode in ("full", "reuse"))
    assert f"{before} <span>→</span> {after} ms" in home and f"{before} ms to {after} ms" in readme
    assert all(f'{inference["prefix_build_ms"]:.1f} ms' in page for page in (home, readme))

    # The opening comparison must agree with the two downloadable recordings.
    replay = home.split('<fieldset class="replay">', 1)[1].split('</fieldset>', 1)[0]
    reduction = 1 - stats["reuse_median_ms"] / stats["full_median_ms"]
    assert f"{reduction:.1%}" in readme
    for stage in ("before", "after"):
        assert f'<strong>{practice[stage]}/{practice["total"]}</strong>' in replay
    assert 'href="#routing"' in replay and 'href="#cuda-profile"' in replay
    assert 'href="#vllm"' in home


def test_cli_assistant_study():
    """Bind the two public verdicts to the individual recorded commands."""
    import sys

    root = Path(__file__).resolve().parents[1]
    study = root / "examples/inference/docs-assistant"
    data = json.loads((root / "site/assets/cli-study.json").read_text())
    report = json.loads((study / "autopilot/report.json").read_text())
    search = json.loads((study / "autopilot/search.json").read_text())
    assert len(search["rounds"]) == 2 and sum(len(r["trials"]) for r in search["rounds"]) == 13
    assert report["decision"] == "blocked"
    assert report["unseen"]["full"] == report["unseen"]["reuse"]
    assert not report["unseen"]["cache_disagreements"]
    assert [(row["prompt"], row["expected"]) for row in data["fresh"]] == [
        tuple(pair) for pair in json.loads((study / "autopilot/unseen.json").read_text())
    ]
    assert [r["model"] for r in data["fresh"]] == [
        row["reuse_answer"] for row in json.loads((study / "autopilot/unseen-explicit.json").read_text())["rows"]
    ]
    for key, summary in [("known", report["development"]), ("fresh", report["unseen"]["reuse"])]:
        for group, source in (("vs_router", "before"), ("vs_model", "model")):
            fixed = {r["id"] for r in data[key] if r[source] != r["expected"] == r["after"]}
            broken = {r["id"] for r in data[key] if r[source] == r["expected"] != r["after"]}
            assert fixed == set(summary[group]["fixed"])
            assert broken == set(summary[group]["regressed"])
    assert {r["id"] for r in data["fresh"] if r["expected"] != r["after"]} == set(report["next_failures"])
    for name in ("README.md", "docs/brand/organization.md"):
        text = (root / name).read_text()
        assert "https://yoomi-labs.github.io/yoomi/cli-assistant/" in text and "96/96" in text
    home = (root / "site/index.html").read_text()
    assert 'href="cli-assistant/"' in home and "84 → 96" in home and "26 → 31" in home
    assert "../assets/cli-study.json" in read_page(root / "site/cli-assistant/index.html").links
    subprocess.run([sys.executable, str(study / "recheck.py")], cwd=root, timeout=30, check=True)


def test_workbench_examples():
    """Bind the interactive training plot, estimated prefix totals and profiling demo to their source data."""
    import re

    from bluefold.training_workflow import _example

    root = Path(__file__).resolve().parents[1]
    home = (root / "site/index.html").read_text(encoding="utf-8")
    plot = (root / "site/workbench.js").read_text(encoding="utf-8")
    _, _, metrics = _example()
    for series, metric, interval in (("training", "loss", 10), ("validation", "eval_loss", 30)):
        points = json.loads(re.search(rf"const {series} = (\[.*?\])", plot)[1])
        assert metrics[metric] == [(i * interval, value, None) for i, value in enumerate(points)]
    data = json.loads((root / "examples/inference/prefix-cache/results.json").read_text())
    for name, value in (("prefill", data["summary"]["full_median_ms"]), ("reuse", data["summary"]["reuse_median_ms"]),
                        ("build", data["prefix_build_ms"])):
        assert f'data-{name}="{value}"' in home
    assert f'max="{data["cases"]}"' in home
    report = json.loads((root / "examples/inference/vllm-simulated.json").read_text())
    for key in ("latencies", "ttfts", "server_queue_times"):
        assert f'{round(report[key][3] * 1000)} ms' in home


def test_homepage_trial_comparison():
    """Each bar shows the same practice cases, ordered by receipt ID, as the offline demo."""
    import re

    site = Path(__file__).resolve().parents[1] / "site"
    script = (site / "workbench.js").read_text(encoding="utf-8")
    strips = dict(re.findall(r'^\s*(\d+): "([01]+)",$', script, re.MULTILINE))
    assert set(strips) == {"120", "60", "90"}
    assert {len(strip) for strip in strips.values()} == {40}
    for steps in (60, 90):
        report = api.training_comparison_example(steps=steps)
        cases = sorted(report["cases"], key=lambda case: case["id"])
        assert len(cases) == 40
        for i, case in enumerate(cases):
            assert case["id"] == f"RF-{i + 1:03}"
            assert (strips["120"][i] == "1") == (case["outcome"] in {"retained", "regressed"})
            assert (strips[str(steps)][i] == "1") == (case["outcome"] in {"retained", "fixed"})
        result = report["practice"]
        assert strips[str(steps)].count("1") == result["after"]
        assert f'{result["fixed"]} fixes' in script
    assert api.training_comparison_example()["recommendation"]["change"] == {"maxSteps": 90}
    assert api.training_comparison_example(steps=90)["recommendation"]["action"] == "verify"
    error = api.training_comparison_example("RF-030")
    assert f'RF-030 was {error["right"]}. The 60-step run called it {error["after"]}.' in script


def test_workspace_tour():
    """Keep the homepage, interactive demos and desktop tour in sync with the README."""
    from html.parser import HTMLParser

    class Tour(HTMLParser):
        def __init__(self):
            super().__init__()
            self.views = {}
            self.workflows = []
            self.tabs = []
            self.in_tabs = False
            self.panels = []
            self.slides = {}
            self.tour_section = None
            self.current = None

        def handle_starttag(self, tag, attrs):
            fields = dict(attrs)
            if fields.get("class") == "paths":
                self.in_tabs = True
            if self.in_tabs and tag == "a":
                self.tabs.append(fields["href"])
            if fields.get("class") == "path":
                self.panels.append(fields["id"])
            if fields.get("class") in {"path", "product-shots"}:
                self.tour_section = fields["id"]
                self.slides[self.tour_section] = []
            if tag == "a" and "data-note" in fields:
                assert fields["data-note"].strip()
                self.slides[self.tour_section].append(fields)
            assert tag != "video"
            if fields.get("class") == "showcase":
                self.current = fields["id"]
            if tag == "details" and "data-view" in fields:
                self.views[fields["id"]] = fields["data-view"]
                if "open" in fields:
                    self.current = fields["id"]
            if tag == "img" and self.current:
                assert fields.get("alt")
                self.workflows.append((self.current, fields["src"]))

        def handle_endtag(self, tag):
            if tag == "div":
                self.in_tabs = False
            if tag == "section":
                self.tour_section = None
                self.current = None

    root = Path(__file__).resolve().parents[1]
    tour = Tour()
    home = (root / "site/index.html").read_text(encoding="utf-8")
    tour.feed(home)
    readme = (root / "README.md").read_text(encoding="utf-8")
    title = "Your own AI research team."
    desktop_title = "Your personal agent for AI engineering."
    package_description = "An open-source desktop agent for AI research, post-training, inference, and agent development."
    assert f"<title>Yoomi — {title}</title>" in home
    heading = home.split('<h1 id="headline">', 1)[1].split('</h1>', 1)[0]
    assert heading.replace("<span>", "").replace("</span>", "") == title
    assert f"{desktop_title} {package_description}" in (root / "bluefold/cli.py").read_text(encoding="utf-8")
    assert package_description in (root / "pyproject.toml").read_text(encoding="utf-8")
    workbench = (root / "ui/src/pages/home.tsx").read_text(encoding="utf-8")
    assert all(term in workbench for term in ("Post-training", "Inference", "GPU profiling", "View experiments"))
    assert f'content="{desktop_title} {package_description}"' in (root / "ui/index.html").read_text(encoding="utf-8")
    assert json.loads((root / "desktop/package.json").read_text(encoding="utf-8"))["description"] == package_description
    assert (root / "site/icon.svg").read_bytes() == (root / "ui/public/icon.svg").read_bytes()
    tagline = "Yoomi is an open-source desktop app for testing AI agents and models on your own workload."
    assert f'<meta name="description" content="{tagline}">' in home
    assert f'<meta property="og:description" content="{tagline}">' in home
    assert f"<p>{tagline}</p>" in home
    assert f'<p align="center">{tagline}</p>' in readme
    assert f'alt="Yoomi — {title}"' in readme
    assert 'src="docs/brand/readme.png"' in readme
    profile = (root / "docs/brand/organization.md").read_text(encoding="utf-8")
    assert title in profile and tagline in profile
    promise = "Ask Codex or Claude Code for a fix. Compare both versions on the same cases. See what got faster and which answers broke."
    assert f'<p class="promise">{promise}</p>' in home
    assert f'<p align="center">{promise}</p>' in readme
    assert promise in profile
    guidelines = (root / "docs/brand/README.md").read_text(encoding="utf-8")
    assert all(line in guidelines for line in (title, tagline, promise))
    assert f'<meta property="og:title" content="Yoomi — {title}">' in home
    for document in (home, readme, profile):
        assert "docs/experiment-memory.md" in document
        assert "docs/kernel-profiling.md#compare-a-kernel-change" in document
    brand = (root / "ui/scripts/brand-assets.mjs").read_text(encoding="utf-8")
    assert title in brand and "site/assets/loop.svg" in brand and (root / "site/assets/loop.svg").is_file()
    for path, width, height in (
        ("docs/brand/avatar.png", 800, 800),
        ("docs/brand/readme.png", 1600, 420),
        ("docs/brand/github.png", 1280, 640),
        ("site/assets/yoomi.png", 1200, 630),
    ):
        png = (root / path).read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert int.from_bytes(png[16:20], "big") == width
        assert int.from_bytes(png[20:24], "big") == height

    base = "https://yoomi-labs.github.io/yoomi/"
    assert tour.panels == ["post-training", "inference", "profiling", "example"]
    assert tour.tabs == [f"#{panel}" for panel in tour.panels]
    for document in (readme, profile):
        links = [document.index(base + tab) for tab in [*tour.tabs, "#experiments"]]
        assert links == sorted(links)
    assert f"](docs/pictures/inference-debug.gif)]({base}#inference)" in readme
    assert (root / "docs/pictures/inference-debug.gif").read_bytes().startswith(b"GIF89a")
    assert list(tour.slides) == ["inside", "routing-shots", "assistant-shots", *tour.panels]
    shots = {
        "inside": ["agent-review", "trial-results", "token-flow", "gpu-layout", "cuda-kernels", "agents-1"],
        "routing-shots": ["banking-review", "real-1", "real-2", "real-3"],
        "assistant-shots": ["real-4", "real-5", "real-6"],
    }
    assert tour.slides["inside"][-1]["data-demo"] == "#stability"
    assert f"](site/assets/slides/agents-1.webp)]({base}#example)" in readme
    for section, names in shots.items():
        assert [slide["href"] for slide in tour.slides[section]] == [f"assets/slides/{name}.webp" for name in names]
        for slide in tour.slides[section]:
            for key in ("href", "data-mobile"):
                if key in slide:
                    assert (root / "site" / slide[key]).read_bytes()[8:12] == b"WEBP"
    for name in [*shots["inside"], "agent-review-light"]:
        assert f"site/assets/slides/{name}.webp" in readme
        assert (root / "site/assets/slides" / f"{name}.webp").is_file()
    for panel, count in (("post-training", 3), ("inference", 5), ("profiling", 4), ("example", 4)):
        name = {"example": "agents", "post-training": "training"}.get(panel, panel)
        assert len(tour.slides[panel]) == count
        for i, slide in enumerate(tour.slides[panel], 1):
            assert slide["href"] == f"assets/slides/{name}-{i}.webp"
            if panel in {"post-training", "profiling", "example"}:
                assert slide["data-mobile"] == f"assets/slides/{name}-{i}-mobile.webp"
            for src in {slide["href"], slide.get("data-mobile", slide["href"])}:
                data = (root / "site" / src).read_bytes()
                assert data[:4] == b"RIFF" and data[8:12] == b"WEBP"
                assert b"ANIM" not in data[:40]
    assert ".mp4" not in home
    assert 'aria-label="Previous screenshot"' in home and 'aria-label="Next screenshot"' in home
    assert 'aria-label="Auto-advance slides" aria-pressed="false"' in home
    for lab in ("sampling", "overlap", "refund-comparison", "prefix-cache", "experiments", "models", "optional"):
        assert f'id="{lab}"' in home
    assert tour.workflows == [
        ("train", "assets/dark/workbench.png"),
        ("serving", "assets/dark/inference.png"),
        ("research", "assets/dark/research.png"),
        ("connect", "assets/dark/connect.png"),
    ]
    assert f'href="{base}#post-training"><img src="site/assets/dark/training.png"' in readme
    for panel, src in tour.workflows:
        assert f'id="{panel}"' in home
        assert (root / "site" / src).is_file()
        assert f"](site/{src})" in readme
    previews = {Path(src).stem for _, src in tour.workflows} | set(tour.views.values())
    for name in previews:
        for width in (750, 1250):
            assert (root / f"site/assets/preview/{name}-{width}.webp").is_file()
    steps = ["evaluate", "diagnose", "improve", "verify"]
    assert list(tour.views)[:5] == ["connect", *steps]
    for step, view in tour.views.items():
        assert (root / f"site/assets/dark/{view}.png").is_file()
        image = f"site/assets/{view}.png"
        assert (root / image).is_file()
        if step in steps:
            assert f"]({image})" in readme


def read_page(path):
    from html.parser import HTMLParser

    class Page(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = set()
            self.ids = set()
            self.star_links = []
            self.anchor = None
            self.canonicals = []
            self.meta = {}
            self.headings = 0
            self.titles = []
            self.capture = None
            self.table_rows = []
            self.in_body = False

        def handle_starttag(self, tag, attrs):
            fields = dict(attrs)
            if tag == "tbody":
                self.in_body = True
            if tag == "tr" and self.in_body:
                self.table_rows.append([])
            if "id" in fields:
                self.ids.add(fields["id"])
            if tag == "a" and "href" in fields:
                self.links.add(fields["href"])
                self.anchor = fields["href"]
            if tag == "link" and fields.get("rel") == "canonical":
                self.canonicals.append(fields["href"])
            if tag == "meta":
                key = fields.get("name") or fields.get("property")
                if key in {"description", "og:url", "og:image"}:
                    assert key not in self.meta, (path, key)
                    self.meta[key] = fields["content"].strip()
            if tag == "h1":
                self.headings += 1
            if tag == "title" or (tag == "script" and fields.get("type") == "application/ld+json"):
                self.capture = tag

        def handle_data(self, data):
            if self.in_body and data.strip():
                self.table_rows[-1].append(data.strip())
            if self.anchor is not None and data.strip().startswith("Star "):
                self.star_links.append((data.strip(), self.anchor))
            if self.capture == "title":
                self.titles.append(data.strip())
            if self.capture == "script":
                json.loads(data)

        def handle_endtag(self, tag):
            if tag == "tbody":
                self.in_body = False
            if tag == "a":
                self.anchor = None
            if tag == self.capture:
                self.capture = None

    page = Page()
    page.feed(path.read_text(encoding="utf-8"))
    page.close()
    return page


def test_site_discovery():
    """Follow static links from the homepage and check each page's search and share metadata."""
    import xml.etree.ElementTree as ET
    from urllib.parse import unquote, urljoin, urlsplit

    site = Path(__file__).resolve().parents[1] / "site"
    base = "https://yoomi-labs.github.io/yoomi/"
    pages = {base + p.relative_to(site).as_posix().removesuffix("index.html"): read_page(p)
             for p in site.rglob("index.html")}
    sitemap = ET.parse(site / "sitemap.xml")
    locations = sitemap.findall("s:url/s:loc", {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"})
    assert sorted(loc.text for loc in locations) == sorted(pages)

    seen, pending = set(), {base}
    while pending:
        url = pending.pop()
        seen.add(url)
        page = pages[url]
        assert page.canonicals == [url] and page.meta["og:url"] == url
        assert page.headings == 1 and len(page.titles) == 1 and page.titles[0], url
        assert page.meta["description"], url
        image = page.meta["og:image"]
        assert image.startswith(base) and (site / image.removeprefix(base)).is_file(), image
        for href in page.links:
            link = urlsplit(urljoin(url, href))
            if link.netloc != urlsplit(base).netloc:
                continue
            target = link._replace(query="", fragment="").geturl()
            assert target.startswith(base), (url, href)
            if target.endswith("/index.html"):
                target = target.removesuffix("index.html")
            if target not in pages:
                assert (site / unquote(target.removeprefix(base))).is_file(), (url, href)
                continue
            assert not link.fragment or unquote(link.fragment) in pages[target].ids, (url, href)
            if target not in seen:
                pending.add(target)
    assert seen == set(pages)
    assert len({page.titles[0] for page in pages.values()}) == len(pages)
    assert len({page.meta["description"] for page in pages.values()}) == len(pages)


def test_labs_links():
    """Each lab and its reproduction guide have static links."""
    root = Path(__file__).resolve().parents[1]
    home = read_page(root / "site/index.html")
    labs = read_page(root / "site/labs/index.html")
    assert {"#labs", "labs/", "paper/?k=3", "labs/template-overlap/"} <= home.links
    assert {"../cli-assistant/", "../paper/?k=3", "template-overlap/", "../#download"} <= labs.links
    assert "https://github.com/yoomi-labs/yoomi/blob/main/docs/cli-assistant-study.md" in labs.links
    for example in ("paper-to-experiment", "template-overlap"):
        assert f"https://github.com/yoomi-labs/yoomi/tree/main/examples/{example}" in labs.links
        assert (root / "examples" / example / "README.md").is_file()


@pytest.mark.skipif(not shutil.which("node"), reason="Browser scoring runs in JavaScript")
def test_labs_recorded_results():
    """Check the lab tables against the recorded command comparisons and voting replay."""
    site = Path(__file__).resolve().parents[1] / "site"
    script = """
        global.window = {}
        require("./paper/recording.js")
        require("./paper/experiment.js")
        const { score, compareOrder } = window.bluefoldExperiment
        console.log(JSON.stringify([3, 5, 7].map(k => {
            const result = score(window.bluefoldRecording, k)
            const n = result.rows.length
            return [k + " samples", result.after.totalTokens.toLocaleString("en-US"),
                result.after.pass + "/" + n, compareOrder(result).pass + "/" + n]
        })))
    """
    expected = json.loads(subprocess.check_output(["node", "-e", script], cwd=site, timeout=10))
    study = json.loads((site / "assets/cli-study.json").read_text())
    commands = []
    for label, key in [("Known", "known"), ("Fresh", "fresh")]:
        rows = study[key]
        correct = [sum(r[k] == r["expected"] for r in rows) for k in ("before", "after")]
        lost = sum(r["before"] == r["expected"] != r["after"] for r in rows)
        commands.append([label, *(f"{n}/{len(rows)}" for n in correct), str(lost)])
    assert read_page(site / "labs/index.html").table_rows == commands + expected


@pytest.mark.skipif(not shutil.which("node"), reason="Browser scoring runs in JavaScript")
def test_inference_replay():
    """Replaying a tie in reverse must preserve the selected samples and their cost."""
    site = Path(__file__).resolve().parents[1] / "site"
    script = """
        const assert = require("node:assert/strict")
        global.window = {}
        require("./paper/recording.js")
        require("./paper/experiment.js")
        const data = window.bluefoldRecording
        const { compareBudget, score, compareOrder } = window.bluefoldExperiment
        const initial = JSON.stringify(data)
        for (const [k, tokens, hits, reversedHits] of [[3, 10273, 8, 5], [5, 17220, 8, 10], [7, 24167, 9, 8]]) {
            const study = score(data, k)
            const normal = compareBudget(data, k)
            const reverse = compareBudget(data, k, true)
            assert.equal(normal.total, study.after.totalTokens)
            assert.equal(normal.correct, study.after.pass)
            assert.equal(reverse.correct, compareOrder(study).pass)
            assert.deepEqual([normal.total, normal.correct, normal.original], [tokens, hits, 8])
            assert.deepEqual([reverse.total, reverse.correct, reverse.original], [tokens, reversedHits, 10])
            assert.equal(normal.baseline, 17220)
            assert.equal(reverse.baseline, normal.baseline)
            normal.rows.forEach((row, i) => {
                const other = reverse.rows[i]
                assert.equal(other.tokens, row.tokens)
                assert.deepEqual(other.answers, [...row.answers].reverse())
                assert.equal(other.id, row.id)
                assert.equal(other.orderChanged, row.answer !== other.answer)
            })
        }
        const example = compareBudget(data, 3).rows[7]
        assert.deepEqual(example.answers, [null, 70, 56])
        assert.equal(example.tied, true)
        assert.equal(example.answer, 70)
        assert.equal(compareBudget(data, 3, true).rows[7].answer, 56)
        assert.equal(JSON.stringify(data), initial)
        assert.throws(() => compareBudget(data, 4), RangeError)
    """
    subprocess.run(["node", "-e", script], cwd=site, check=True, timeout=10)


@pytest.mark.skipif(not shutil.which("node"), reason="Browser scoring runs in JavaScript")
def test_equal_scores_different_goals():
    """Equal vote scores and costs do not imply equal regression outcomes."""
    site = Path(__file__).resolve().parents[1] / "site"
    script = """
        const assert = require("node:assert/strict")
        global.window = {}
        require("./paper/recording.js")
        require("./paper/experiment.js")
        const data = window.bluefoldRecording
        const { score } = window.bluefoldExperiment
        const initial = JSON.stringify(data)
        // Reorder the same three draws for every question, independently of the other run.
        for (const [order, fixed, regressed, met, answer, change] of [
            [[0, 2, 1], 5, 1, false, 56, "Regressed"],
            [[1, 0, 2], 4, 0, true, 70, "Correct"],
        ]) {
            const recording = structuredClone(data)
            for (const row of recording.cases) {
                const draws = row.samples.slice(0, 3)
                row.samples = order.map(i => draws[i])
            }
            const result = score(recording, 3)
            assert.equal(result.rows.length, 16)
            assert.equal(result.after.pass, 7)
            assert.equal(result.after.totalTokens, 10273)
            assert.equal(result.fixed, fixed)
            assert.equal(result.regressed, regressed)
            assert.equal(result.met, met)
            const example = result.rows.find(row => row.id === "Q08")
            assert.equal(example.greedy.answer, 70)
            assert.equal(example.before, true)
            assert.equal(example.tied, true)
            assert.equal(example.answer, answer)
            assert.equal(example.after, met)
            assert.equal(example.change, change)
        }
        assert.equal(JSON.stringify(data), initial)
    """
    subprocess.run(["node", "-e", script], cwd=site, check=True, timeout=10)


def test_community_links():
    """Check the contributor paths without contacting GitHub."""
    from urllib.parse import parse_qs, urlsplit

    root = Path(__file__).resolve().parents[1]
    page = read_page(root / "site/index.html")
    projects = read_page(root / "site/community/index.html")
    paper = read_page(root / "site/paper/index.html")
    replay = "paper/?k=3&q=Q08#order"
    assert {"community/", replay} <= page.links
    assert {"../" + replay, "../#stability", "../#post-training", "../#profiling", "../#experiments"} <= projects.links
    assert {"areas", "review"} <= projects.ids and "order" in paper.ids
    assert {"#community", "#stability", "#example", "#download", "#experiment"} <= page.links
    assert {"#connect", "#train", "#inference", "#research"} <= page.links
    repo = "https://github.com/yoomi-labs/yoomi/"
    hero = ("Star on GitHub", repo.rstrip("/"))
    result = ("Star Yoomi on GitHub", repo.rstrip("/"))
    assert hero in page.star_links and result in page.star_links
    assert paper.star_links.count(result) == 2  # Sample vote and reversed order.
    assert {repo + "blob/main/ROADMAP.md", repo + "issues/1", repo + "issues/4"} <= page.links
    assert result in projects.star_links
    assert "../community/" in paper.links
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "https://yoomi-labs.github.io/yoomi/community/" in readme
    open_tasks = {link for link in page.links & projects.links if link.startswith(repo + "issues?")
                    and any('label:"help wanted"' in query
                            for query in parse_qs(urlsplit(link).query).get("q", []))}
    profile = (root / "docs/brand/organization.md").read_text(encoding="utf-8")
    assert any(url in readme and url in profile for url in open_tasks)
    assert {"team", "batch-check"} <= page.ids
    assert {"#team", "#batch-check"} <= page.links
    guide = "docs/connect.md#run-a-team-in-yoomi"
    assert repo + "blob/main/" + guide in page.links
    for copy in (readme, profile):
        assert guide in copy
        assert "https://yoomi-labs.github.io/yoomi/#batch-check" in copy
    assert repo + "issues/7" in paper.links
    assert {repo + "issues/" + n for n in ("7", "8", "9")} <= projects.links
    assert repo + "blob/main/MAINTAINERS.md" in projects.links
    templates = set()
    for link in page.links | projects.links:
        if link.startswith(repo + "blob/main/"):
            assert (root / link.removeprefix(repo + "blob/main/").split("#")[0]).is_file()
        if link.startswith(repo + "issues/new?"):
            name, = parse_qs(urlsplit(link).query)["template"]
            assert (root / ".github/ISSUE_TEMPLATE" / name).is_file()
            templates.add(name)
    assert {"case.yml", "compatibility.yml", "experiment.yml", "review.yml"} <= templates


def test_routing_comparison_matches_recorded_tasks():
    root = Path(__file__).resolve().parents[1]
    example = api.agent_routing_example()
    report = api.evaluate_agent_routing(example)
    for name in ("site/index.html", "README.md"):
        text = (root / name).read_text()
        assert f'router got {report["routed"]["passed"]} of {len(example["cases"])}' in text
        assert f'would average {report["randomMix"]["expectedPasses"]:.1f}' in text
        assert "examples/inference/docs-assistant/route-study.md" in text


def test_t4_profile_matches_both_recordings():
    from importlib import import_module

    replay = import_module("examples.inference.kv-profile.replay")
    report, followup = replay.load(), replay.sweep()
    root = Path(__file__).resolve().parents[1]
    home = (root / "site/index.html").read_text()
    readme = (root / "README.md").read_text()
    profile = (root / "docs/brand/organization.md").read_text()
    assert 'id="speed-run" name="recording" checked' in home
    hero = home.split('class="report speed">')[1].split("</a>")[0]
    study = home.split('id="cuda-profile"')[1].split('class="trace-next"')[0]
    result = study.split('id="gpu-result"')[1]
    for page in (hero, readme, profile):
        assert "#cuda-profile" in page and "6.73×" not in page
    assert "KV off" not in study and "KV off" not in hero
    groups = {(row["inputTokens"], row["batch"]): row for row in followup["groups"]}
    for page in (hero, readme):
        for length in (1024, 4096):
            arm = groups[length, 4]["stock"]
            assert f'{arm["outputTokensPerSecond"]:.2f}' in page
            assert f'{arm["firstTokenMs"]:,.0f} ms' in page
            assert f'{arm["interTokenMs"]:.2f} ms' in page
    for batch in (1, 4):
        change = groups[4096, batch]["stock"]["interTokenMs"] - groups[1024, batch]["stock"]["interTokenMs"]
        assert f"{round(change, 2):g} ms" in hero
    long_batch = groups[4096, 4]
    for name in ("decodeMs", "firstTokenMs"):
        assert f'{long_batch["stock"][name]:,.2f} ms' in study
    for page in (study, readme, profile):
        assert f'{report["copy"]["count"]:,} copies' in page
        assert f'{report["copy"]["ms"]:.2f} ms' in page
        assert f'{report["attention"]["ms"]:.2f} ms' in page
    assert f'{report["copy"]["pct"]:.2f}%' in study
    for group in ("copy", "cat", "attention"):
        assert f'<td>{report[group]["count"]:,}</td><td>{report[group]["ms"]:.2f} ms</td>' in study
    for length in (128, 1024, 4096):
        single, batch = (groups[length, b]["decodeReductionPct"] for b in (1, 4))
        assert f'<th scope="row">{length:,}</th><td>{single:.2f}%</td><td>{batch:.2f}%</td>' in result
    for page in (result, readme):
        assert f'{followup["matchingSequences"]}/{followup["sequences"]}' in page
        assert f'{long_batch["elapsedReductionPct"]:.2f}%' in page
        assert f'{long_batch["grouped"]["interTokenMs"]:.2f} ms' in page
    assert f'href="assets/runs/{replay.TRACE.name}" download' in study
    capture = json.loads(replay.TRACE.read_text())
    durations = [[] for _ in range(report["decodeSteps"])]
    for row in capture["launches"]:
        token, layer, block, spec = row[:4]
        if token > 1 and layer == 9 and block == "self_attn":
            if capture["specs"][spec]["op"] in ("aten::copy_", "aten::_efficient_attention_forward"):
                durations[token - 2].append(row[7])
    assert all(len(step) == 3 for step in durations)
    assert json.loads(study.split("data-trace='")[1].split("'")[0]) == durations


def test_vllm_offline_experiment():
    import runpy

    root = Path(__file__).resolve().parents[1]
    study = root / "examples/inference/vllm-batching"
    replay = runpy.run_path(str(study / "replay.py"))
    data = (study / "results.json").read_bytes()
    assert data == (root / "site/assets/runs/vllm.json").read_bytes()
    record = json.loads(data)
    stats = replay["summarize"](record)
    assert stats["changed"] == 0 and stats["arms"][1]["correct"] == 215
    assert not stats["accepted"] and stats["minSpeedup"] < 1.5
    assert replay["verify"](record, stats) == "failed"
    home = (root / "site/index.html").read_text()
    candidate = stats["arms"][1]
    panel = home.split('id="batch-reason"')[1].split(">")[0]
    assert f'data-min-speedup="{stats["minSpeedup"]}"' in panel
    assert f'data-p95="{candidate["batchP95Ms"]}"' in panel
    assert f'data-worst-p95="{candidate["worstRoundP95Ms"]}"' in panel
    assert f'data-changed="{stats["changed"]}"' in panel
    section = home.split('<article id="vllm">')[1].split("</article>")[0]
    for arm, trace in zip(stats["arms"], record["profiles"], strict=True):
        assert trace["batch"] == arm["batch"]
        assert f'{trace["launches"]:,}' in section
        assert f'{arm["medianItemsPerSecond"]:.2f}' in section
        assert f'{arm["batchP95Ms"]:.1f} ms' in section
    baseline = stats["arms"][0]
    assert f'{baseline["batchP95Ms"]:.1f} to {candidate["batchP95Ms"]:.1f} ms' in section
    assert candidate["batchP95Ms"] > 2 * baseline["batchP95Ms"]
    lift = candidate["medianItemsPerSecond"] / baseline["medianItemsPerSecond"] - 1
    assert f"{lift:.0%} gain" in section
    for a, b, speedup in stats["pairedRates"]:
        assert f"<td>{a:.2f}</td><td>{b:.2f}</td><td>{speedup:.2f}×</td>" in section
    for agent in ("codex", "claude"):
        review = json.loads((study / f"{agent}.json").read_text())
        assert review["agent"] == agent and review["reply"]["check"] == "done"
    record["runs"][-1]["ms"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        replay["summarize"](record)


def test_batching_rejects_an_output_swap_even_if_accuracy_is_unchanged():
    import runpy

    study = Path(__file__).resolve().parents[1] / "examples/inference/vllm-batching"
    summarize = runpy.run_path(str(study / "replay.py"))["summarize"]
    rows = [[i, "World"] for i in range(33, 289)]
    baseline = ["Sports"] + ["World"] * 255
    runs = [
        dict(batch=b, answers=baseline, ms=[10] * (256 // b))
        for b in [1, 4, 4, 1] * 2
    ]
    record = dict(rows=rows, runs=runs)
    assert summarize(record)["accepted"]
    for run in runs:
        if run["batch"] == 4:
            run["answers"] = baseline[::-1]
    stats = summarize(record)
    assert stats["lost"] == stats["fixed"] == 1
    assert stats["changed"] == 2 and not stats["accepted"]
