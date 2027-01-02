"""Reviewed, pull-only inference telemetry. No prompts, background sampler or on-disk history."""

import contextlib
import http.client
import json
import secrets
import socket
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from . import (
    benchmark_gpu,
    benchmark_transport,
    computers,
    gpu_hardware,
    gpu_topology,
    inference_engine,
    metric_loop,
    model_servers,
    platforms,
)
from .engine import Problem
from .engine.api import call
from .engine.files import digest

_PATHS = ("/metrics", "/version", "/server_info?config_format=json", "/get_server_info", "/v1/models")
_MAX_BYTES = 4 * 1024**2
_IDLE = 90
_CHANGED = "The monitoring destination or scope changed. Review the connection again."
_STOPPED = "Monitoring stopped or expired. Review the connection to start again."


@call
def inference_live_options():
    """List saved destinations without contacting them."""
    return dict(servers=[dict(s, local=benchmark_gpu.location(s) == "local") for s in benchmark_transport.options()],
                computers=[] if platforms.WINDOWS else [dict(name=c["name"], host=c["host"]) for c in computers.listing()])


def _resolve(target):
    if not isinstance(target, dict):
        raise Problem("Choose a local port, model server or SSH computer.")
    if "localPort" in target and not set(target) - {"localPort", "model"}:
        port = target["localPort"]
        if type(port) is not int or not 1 <= port <= 65535:
            raise Problem("Enter a local port from 1 to 65535.")
        address = f"http://127.0.0.1:{port}/v1"
        model = model_servers._profile("Local", address, target.get("model", "auto"))["model"]
        return dict(transport="server", address=address, server=None, host=None, computer=None), model if "model" in target else None
    resolved = benchmark_transport.describe({"model": "auto", **target} if "computer" in target else target, require_key=False)
    return resolved, resolved["model"] if "model" in target or "server" in target else None


def _review(target, gpu, dcgmPort, gpuOnly, useKey, topology=False):
    if any(type(flag) is not bool for flag in (gpu, gpuOnly, useKey, topology)) or ((gpuOnly or topology) and not gpu):
        raise Problem("Choose the engine and GPU sources to monitor.")
    resolved, model = _resolve(target)
    where = benchmark_gpu.location(resolved)
    if gpu and not where:
        raise Problem("To read GPU metrics, choose a loopback server or saved SSH computer.")
    if dcgmPort is not None and (not gpu or type(dcgmPort) is not int or not 1 <= dcgmPort <= 65535):
        raise Problem("Enable GPU monitoring and enter a DCGM exporter port from 1 to 65535.")
    if useKey and (gpuOnly or not resolved.get("keyEnv")):
        raise Problem("Choose a server with a configured key to authenticate engine reads.")
    if useKey:
        benchmark_transport._credential(resolved["keyEnv"])
    url = urlsplit(resolved["address"])
    base = url.path.removesuffix("/v1")
    paths = [] if gpuOnly else [base + path for path in _PATHS]
    scope = dict(host=resolved["host"], address=None if gpuOnly else f"{url.scheme}://{url.netloc}",
                 paths=paths, model=None if gpuOnly else model, keyEnv=resolved.get("keyEnv") if useKey else None,
                 gpuQuery=gpu_hardware.NVIDIA.query if gpu else None, dcgmPort=dcgmPort, location=where)
    if topology:
        scope["topologyQuery"] = gpu_hardware.NVIDIA.topology_query
    return resolved, dict(scope, stamp=digest([resolved, scope]))


@call
def inference_live_preview(target, gpu=False, dcgmPort=None, gpuOnly=False, useKey=False, topology=False):
    """Review all possible GET paths, the key name and the exact GPU command without I/O to the host."""
    return _review(target, gpu, dcgmPort, gpuOnly, useKey, topology)[1]


@dataclass
class _Session:
    target: dict
    scope: dict
    lock: threading.Lock = field(default_factory=threading.Lock)
    stopped: threading.Event = field(default_factory=threading.Event)
    touched: float = field(default_factory=time.monotonic)
    previous: dict | None = None
    measured: float = 0
    identity: dict | None = None
    refresh: float = 0
    hardware: str | None = None
    fabric: gpu_topology.Monitor = field(default_factory=gpu_topology.Monitor)
    history: deque = field(default_factory=lambda: deque(maxlen=120))
    packets: deque = field(default_factory=lambda: deque(maxlen=30))


_sessions: dict[str, _Session] = {}
_guard = threading.Lock()


def _expire():
    for key, session in list(_sessions.items()):
        if time.monotonic() - session.touched >= _IDLE:
            session.stopped.set()
            del _sessions[key]


@call
def start_inference_live(target, stamp, gpu=False, dcgmPort=None, gpuOnly=False, useKey=False, approved=False, topology=False):
    """Authorize a short-lived session. Only an explicit sample call contacts the host."""
    scope = inference_live_preview(target, gpu, dcgmPort, gpuOnly, useKey, topology)
    if approved is not True or stamp != scope["stamp"]:
        raise Problem(_CHANGED, "not_ready")
    with _guard:
        _expire()
        if len(_sessions) >= 8:
            raise Problem("Stop another monitor before starting this one.", "busy")
        key = secrets.token_hex(16)
        _sessions[key] = _Session(dict(target), scope)
        return dict(id=key)


@call
def stop_inference_live(id):
    """Drop the session and discard any pending result."""
    with _guard:
        if isinstance(id, str) and (session := _sessions.pop(id, None)):
            session.stopped.set()
    return dict(stopped=True)


def _get(url, tunnel, path, key, timeout, limit):
    """Direct, bounded GET. No cookies, proxies, redirects, error bodies or user-specified headers."""
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = (benchmark_transport._Forwarded(tunnel, url.port, timeout) if tunnel else
            cls(url.hostname, url.port, timeout=timeout))
    try:
        with contextlib.closing(conn):
            conn.connect()
            sock = conn.sock

            def abort():
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

            timer = threading.Timer(timeout, abort)
            timer.daemon = True
            timer.start()
            try:
                headers = {"Authorization": f"Bearer {key}"} if key else {}
                conn.request("GET", path, headers=headers)
                with conn.getresponse() as response:
                    if response.status != 200:
                        raise Problem(f"HTTP {response.status}")
                    raw = response.read(limit + 1)
                    if len(raw) > limit or response.length:
                        raise Problem("oversized or incomplete response")
                    body = raw.decode("utf-8")
                    if key and (f"Bearer {key}" in body or len(key) >= 8 and key in body):
                        raise Problem("unsafe response")
                    return body
            finally:
                timer.cancel()
    except (OSError, http.client.HTTPException, ValueError, OverflowError):
        raise Problem("unreachable or invalid response") from None


def _connection(target):
    return (benchmark_transport._forward(target) if target["transport"] == "ssh"
            else contextlib.nullcontext((None, None)))


def _exporter(target, port):
    url = urlsplit(f"http://127.0.0.1:{port}")
    try:
        with _connection(dict(target, port=port)) as (tunnel, _):
            return _get(url, tunnel, "/metrics", None, 4, _MAX_BYTES), None
    except Problem as error:
        return None, f"DCGM exporter on port {port} · {error}."


def _engine(session, target):
    scope = session.scope
    url = urlsplit(target["address"])
    key = benchmark_transport._credential(scope["keyEnv"])
    metadata, metrics, notes = {}, "", []
    refresh = time.monotonic() >= session.refresh
    try:
        with _connection(target) as (tunnel, _):
            try:
                metrics = _get(url, tunnel, scope["paths"][0], key, 4, _MAX_BYTES)
            except Problem as error:
                notes.append(f"Engine metrics · {error}. Check the metrics endpoint and access settings.")
            measured = time.monotonic()
            if refresh:
                for path, name in zip(scope["paths"][1:], _PATHS[1:], strict=True):
                    if session.stopped.is_set() or time.monotonic() - measured >= 5:
                        break
                    if name == "/get_server_info" and "/server_info" in metadata:
                        continue
                    try:
                        data = json.loads(_get(url, tunnel, path, key, 1.5, 512 * 1024))
                        if isinstance(data, dict):
                            metadata[name.partition("?")[0]] = data
                    except (Problem, ValueError, RecursionError):
                        continue
    except Problem as error:
        measured = time.monotonic()
        notes.append(f"Engine connection · {error}")
    seconds = measured - session.measured
    if not metrics or seconds > 75:
        session.previous = None
    try:
        result = inference_engine.inspect_metrics(metrics, scope["model"], previous=session.previous,
                                                   seconds=seconds if session.previous else None, metadata=metadata)
    except (ValueError, OverflowError, RecursionError):
        notes.append("The engine returned invalid or oversized metrics.")
        result = inference_engine.inspect_metrics("")
        metrics = ""
    state = result.pop("state")
    session.previous = state if metrics else None
    session.measured = measured
    identity = session.identity
    # A port can start serving another model, replica or process within the metadata refresh period.
    # The parser fingerprints those labels and process start time without retaining their raw values.
    source = state.get("source")
    result["workload"] = state.get("workload")
    if refresh:
        session.identity = None
        if source and metrics:
            session.identity = dict(source=source, version=result["version"], settings=result["settings"],
                                    evidence=result["evidence"])
            session.refresh = measured + 60
        else:
            # If the endpoint is down, retry just /metrics before making more discovery requests.
            session.refresh = measured + 15 if not metrics or not metadata else 0
    elif identity and identity["source"] == source and metrics:
        result["version"] = result["version"] or identity["version"]
        result["settings"] = {**identity["settings"], **{k: v for k, v in result["settings"].items() if v is not None}}
        result["evidence"] = list(dict.fromkeys(result["evidence"] + identity["evidence"]))
    elif identity or source:
        session.identity = None
        session.refresh = 0
    result["notes"] = notes + result["notes"]
    return result


def _sample(session):
    scope = session.scope
    gpu = bool(scope["gpuQuery"])
    port = scope["dcgmPort"]
    target, checked = _review(session.target, gpu, port, not scope["paths"], bool(scope["keyEnv"]), "topologyQuery" in scope)
    if checked != scope:
        raise Problem(_CHANGED, "not_ready")
    at = int(time.time() * 1000)
    engine, host, notes = None, None, []
    with ThreadPoolExecutor(max_workers=2) as pool:
        devices = pool.submit(gpu_hardware.NVIDIA.inventory, target) if gpu else None
        exporter = pool.submit(_exporter, target, port) if port else None
        if scope["paths"]:
            engine = _engine(session, target)
        if devices:
            dcgm, error = exporter.result() if exporter else (None, None)
            host = gpu_hardware.overlay(gpu_hardware.NVIDIA, devices.result(), dcgm)
            if error:
                notes.append(error)
            if "topologyQuery" in scope and not session.stopped.is_set():
                host["topology"] = session.fabric.sample(
                    host["devices"], engine, session.previous, at, lambda: gpu_hardware.NVIDIA.topology(target),
                )
    return dict(at=at, engine=engine, host=host, notes=notes)


def review_packet(id, stamp):
    with _guard:
        _expire()
        if session := _sessions.get(id):
            return next((p.copy() for p in session.packets.copy() if p["stamp"] == stamp), None)
    return None


@call
def inference_live_sample(id, device=None):
    """Read one snapshot, rejecting concurrent requests and changed destinations."""
    if device is not None and (not isinstance(device, str) or len(device) > 80):
        raise Problem("Choose a GPU in the current sample.")
    with _guard:
        _expire()
        session = _sessions.get(id) if isinstance(id, str) else None
        if not session:
            raise Problem(_STOPPED, "not_found")
        if not session.lock.acquire(blocking=False):
            raise Problem("A sample is already in progress.", "busy")
        session.touched = time.monotonic()
    try:
        before = (session.previous or {}).get("source")
        data = _sample(session)
        data["analysis"] = metric_loop.observe(session, data, device, before, id)
        if session.stopped.is_set():
            raise Problem(_STOPPED, "not_found")
        session.touched = time.monotonic()
        return data
    finally:
        session.lock.release()
