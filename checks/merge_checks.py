"""Local merge checks. Only the merged checkout is executed. CI keeps its full matrix."""

import hashlib
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .merge_scope import select
else:
    from merge_scope import select

CACHE = Path("dist/merge-cache")
WINDOW = CACHE / "window"
VENV = Path(".venv/bin")
NPM = ("--prefer-offline", "--no-audit", "--no-fund")


def run(*args, cwd=".", env=None):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=cwd, check=True, env=env)


def build_input(path):
    # Root .mjs files are browser tests, not part of the Vite build.
    return path.startswith("ui/") and not (path.count("/") == 1 and path.endswith(".mjs") and path != "ui/notices.mjs")


def digest(files):
    result = hashlib.sha256()
    for path in sorted(files):
        result.update(bytes(path) + b"\0")
        result.update(hashlib.sha256(path.read_bytes()).digest())
    return result.hexdigest()


def read(path):
    return path.read_text() if path.is_file() else ""


def dependencies(folder="ui"):
    """Keep node_modules in the checkout. Share the npm download cache across checkouts."""
    node = subprocess.check_output(["node", "--version"], text=True).strip()
    root = Path(folder)
    stamp = root / "node_modules/.bluefold-deps"
    key = node + digest([root / "package.json", root / "package-lock.json"])
    tool = ".bin/vite" if folder == "ui" else "js-yaml"
    if read(stamp) != key or not (stamp.parent / tool).exists():
        flags = ["--ignore-scripts"] if folder == "desktop" else []
        run("npm", "ci", "--prefix", str(root.resolve()), *flags, *NPM, cwd=folder)
        stamp.write_text(key)
    return key


def window(*, notices=True):
    """Build outside tracked files. Reuse only a complete, unmodified build for identical inputs."""
    key = dependencies()
    files = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "ui"])
    sources = [Path(name) for name in files.decode().split("\0") if build_input(name) and Path(name).is_file()]
    key += digest(sources)
    stamp = CACHE / "window.stamp"

    def output():
        return digest(p for p in WINDOW.rglob("*") if p.is_file())

    if (WINDOW / "index.html").is_file() and read(stamp) == key + output():
        print("Reusing the verified window build.", flush=True)
    else:
        stamp.unlink(missing_ok=True)
        run("npm", "run", "build", "--", "--outDir", str(WINDOW.resolve()), "--emptyOutDir", cwd="ui")
        if not (WINDOW / "index.html").is_file():
            raise SystemExit("The window build is incomplete.")
        stamp.write_text(key + output())
    if notices:
        run("npm", "run", "notices", cwd="ui")
    return WINDOW


def build():
    source = window()
    # The caller starts from a clean, tracked window. Remove obsolete chunks.
    run("git", "rm", "--quiet", "-r", "--ignore-unmatch", "--", "bluefold/web")
    shutil.copytree(source, "bluefold/web", dirs_exist_ok=True)


def python_tools():
    stamp = VENV.parent / ".bluefold-dev"
    key = str(Path.cwd()) + digest([Path("pyproject.toml")])
    if not VENV.parent.exists():
        run("uv", "venv", ".venv")
    if read(stamp) != key or not all((VENV / name).is_file() for name in ("loopomi", "pytest", "ruff")):
        run("uv", "pip", "install", "--python", str(VENV / "python"), "-e", ".[dev]")
        stamp.write_text(key)


def browser_tools():
    # Match CI. Keep Playwright outside ui/ so npm ci cannot evict it.
    runner = Path("node_modules/.bin/playwright")
    if not runner.exists() or subprocess.check_output([runner, "--version"], text=True).strip() != "Version 1.66.0":
        run("npm", "install", "--prefix", str(Path.cwd()), "--no-save", "--no-package-lock", *NPM, "playwright@1.66.0")
    run(str(runner), "install", "--only-shell", "chromium",
        env={**os.environ, "PLAYWRIGHT_SKIP_BROWSER_GC": "1"})


def describe(changes):
    tests, suites = select(changes)
    print("Window build:", "yes" if any(map(build_input, changes)) else "no")
    if any(p.startswith("ui/") for p in changes):
        print("Node: ui/*.test.mjs")
    if any(p.startswith("desktop/") for p in changes):
        print("Desktop: npm test")
    print("Python:", " ".join(tests) or "none")
    print("Browser:", " ".join(suites) or "none", flush=True)
    return tests, suites


def check(changes):
    tests, suites = describe(changes)
    if tests or suites or any(p.endswith(".py") for p in changes):
        python_tools()
        run(str(VENV / "ruff"), "check", ".")
    if any(p.startswith("ui/") for p in changes):
        if not any(map(build_input, changes)):
            dependencies()
        run("node", "--experimental-strip-types", "--test", *sorted(str(p) for p in Path("ui").glob("*.test.mjs")))
    if any(p.startswith("desktop/") for p in changes):
        dependencies("desktop")
        run("npm", "test", cwd="desktop")
    if suites:
        browser_tools()
    with ThreadPoolExecutor(max_workers=3) as pool:
        checks = []
        if tests:
            checks.append(pool.submit(run, str(VENV / "pytest"), "-q", "-n", "4", *tests))
        for suite in suites:
            checks.append(pool.submit(run, "node", suite + ".mjs", cwd="ui"))
        for job in checks:
            job.result()
