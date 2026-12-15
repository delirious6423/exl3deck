#!/usr/bin/env python3
"""
exl3deck_serve.py — Zero-Dependency OpenAI-Compatible HTTP/1.1 + SSE Server
for delirious6423/exl3deck on Steam Deck OLED (gfx1033, 12 GiB Unified RAM).

Implements shifter-780m's proven serving ergonomics using Python 3.9+ stdlib only:
  1. Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (stream & non-stream).
  2. 0.5s SSE prefill progress heartbeats (`: prefill_heartbeat ...`) so OpenCode, Cline,
     Continue, and VS Code clients never time out during long 4K–16K prefills.
  3. Ephemeral utility-prompt isolation: auto-title, summary, and classification prompts
     bypass the live StickySawtoothCompactor and IK2PFX03 session directory so they NEVER
     clobber the active coding session's KV prefix cache.
  4. `reasoning_effort` (`low` / `medium` / `high`) mapped cleanly to Inkling-2-Mini's
     loop passes (`--loop-passes 1|2|3`).
  5. Subprocess wrapper around `./src/inkling2_cli` using `--model-dir`, `--prefix-cache`,
     private 0600 `--prompt-file`, `--gpu-priority low`, incremental UTF-8 decoding,
     and full process-group SIGTERM/SIGKILL reaping on client disconnect.
"""
from __future__ import annotations

import argparse
import codecs
import json
import math
import os
import queue
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Optional, Tuple

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from exl3deck_compaction import (
    CompactionConfig,
    CompactionStats,
    StickySawtoothCompactor,
    extract_image_urls,
    message_text,
    read_mem_available_mib,
)


_UTILITY_PROMPT_RE = re.compile(
    r"(?i)(?:"
    r"generate\s+a\s+(?:short|concise|brief)?\s*title|"
    r"title\s+for\s+this\s+conversation|"
    r"summarize\s+this\s+(?:conversation|chat|session)\s+in\s+\d+\s+words?|"
    r"return\s+only\s+a\s+(?:short\s+)?title|"
    r"write\s+a\s+(?:1-line|one-line|concise)\s+commit\s+message|"
    r"classify\s+the\s+intent"
    r")"
)


def is_ephemeral_utility_request(body: Dict[str, Any], messages: List[Dict[str, Any]]) -> bool:
    """Detect background IDE utility requests that must never touch live session state."""
    if body.get("ephemeral") is True:
        return True
    meta = body.get("metadata")
    if isinstance(meta, dict) and meta.get("ephemeral") is True:
        return True
    if len(messages) > 3:
        return False
    combined = "\n".join(message_text(m) for m in messages)
    if len(combined) > 2000:
        return False
    return bool(_UTILITY_PROMPT_RE.search(combined))


def map_reasoning_effort(effort: Optional[str]) -> Tuple[int, str]:
    """Map OpenAI `reasoning_effort` to Inkling-2-Mini loop_passes (1, 2, or 3)."""
    if not effort:
        return 3, "high"
    e = str(effort).strip().lower()
    if e in ("low", "minimal", "none"):
        return 1, "low"
    if e in ("medium", "med", "balanced"):
        return 2, "medium"
    return 3, "high"


_SPECIAL_TOK_RE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")


def sanitize_chatml_text(txt: str) -> str:
    """Neutralize literal ChatML control tokens inside user/tool file contents."""
    return _SPECIAL_TOK_RE.sub("<\u200b|\\1|\u200b>", txt)


def format_chat_prompt(messages: List[Dict[str, Any]]) -> str:
    """Format OpenAI messages into Inkling-2-Mini ChatML safely with tool_call_id preservation."""
    chunks: List[str] = []
    for m in messages:
        role = sanitize_chatml_text(str(m.get("role", "user")))
        txt = sanitize_chatml_text(message_text(m))
        if role == "tool":
            tc_id = sanitize_chatml_text(str(m.get("tool_call_id") or ""))
            fn_name = sanitize_chatml_text(str(m.get("name") or ""))
            attrs = " ".join(
                a for a in (f'id="{tc_id}"' if tc_id else "", f'name="{fn_name}"' if fn_name else "") if a
            )
            txt = f"<tool_response{(' ' + attrs) if attrs else ''}>\n{txt}\n</tool_response>"
        tcs = m.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            tc_json = sanitize_chatml_text(json.dumps(tcs, separators=(",", ":")))
            txt = (txt + "\n" if txt else "") + f"<tool_calls>{tc_json}</tool_calls>"
        chunks.append(f"<|im_start|>{role}\n{txt}<|im_end|>")
    chunks.append("<|im_start|>assistant\n")
    return "\n".join(chunks)


def _terminate_and_reap(proc: subprocess.Popen) -> None:
    """Terminate an entire subprocess session cleanly and reap it to prevent VRAM/zombie leaks."""
    if proc.poll() is None:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass


class InferenceBackend:
    """Abstract streaming inference backend."""

    def stream_completion(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        loop_passes: int,
        ephemeral: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[str, str]]:
        raise NotImplementedError


class PersistentAgentJSONLBackend(InferenceBackend):
    """
    Wave-5.5 + Wave-4 Synergy: Keeps ONE resident `inkling2_cli --agent-jsonl` process alive
    in GTT (10.72 GiB) with Wave-4's 8-slot in-VRAM LCP Turn Ring, zero cold-boot GTT remap,
    and a bounded 64-line stderr diagnostic ring buffer.
    """

    def __init__(
        self,
        cli_path: str,
        model_dir: str,
        prefix_cache_dir: str = "",
        gpu_priority: str = "low",
        layers_per_submit: int = 8,
        extra_args: Optional[List[str]] = None,
    ) -> None:
        self.cli_path = cli_path
        self.model_dir = model_dir
        self.prefix_cache_dir = prefix_cache_dir
        self.gpu_priority = gpu_priority
        self.layers_per_submit = layers_per_submit
        self.extra_args = list(extra_args or [])
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_ring: "deque[str]" = deque(maxlen=64)
        self._lock = threading.Lock()

    @property
    def recent_stderr(self) -> List[str]:
        return list(self._stderr_ring)

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw in iter(pipe.readline, b""):
                ln = raw.decode("utf-8", errors="replace").rstrip()
                if ln:
                    self._stderr_ring.append(ln)
        except OSError:
            pass

    def _ensure_started(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = [
            self.cli_path,
            "--agent-jsonl",
            "--model-dir", self.model_dir,
            "--gpu-priority", self.gpu_priority,
        ]
        if self.layers_per_submit > 0:
            cmd.extend(["--layers-per-submit", str(self.layers_per_submit)])
        if self.prefix_cache_dir:
            cmd.extend(["--prefix-cache", self.prefix_cache_dir])
        cmd.extend(self.extra_args)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        assert proc.stderr is not None
        threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True).start()
        self._proc = proc
        return proc

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.write(b'{"cmd":"shutdown"}\n')
                        self._proc.stdin.flush()
                except OSError:
                    pass
                _terminate_and_reap(self._proc)
                self._proc = None

    def stream_completion(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        loop_passes: int,
        ephemeral: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[str, str]]:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            req_obj = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "loop_passes": loop_passes,
                "ephemeral": bool(ephemeral),
            }
            yield ("prefill_start", "")
            proc.stdin.write((json.dumps(req_obj, separators=(",", ":")) + "\n").encode("utf-8"))
            proc.stdin.flush()
            fd = proc.stdout.fileno()
            buf = bytearray()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    # Terminate & reap the resident daemon so an in-flight JSONL reply
                    # can never bleed into the next request on stdout (framing desync).
                    _terminate_and_reap(proc)
                    self._proc = None
                    yield ("done", "cancelled")
                    return
                ready, _, _ = select.select([fd], [], [], 0.2)
                if not ready:
                    if proc.poll() is not None:
                        tail_err = " | ".join(self.recent_stderr[-5:])
                        raise RuntimeError(f"Resident --agent-jsonl daemon exited: {tail_err}")
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                buf.extend(chunk)
                nl = buf.find(b"\n")
                if nl >= 0:
                    line = bytes(buf[:nl]).decode("utf-8", errors="replace").strip()
                    obj = json.loads(line)
                    choices = obj.get("choices") or []
                    text = ""
                    finish = "stop"
                    if choices:
                        msg = choices[0].get("message") or {}
                        text = msg.get("content") or ""
                        finish = choices[0].get("finish_reason") or "stop"
                    if text:
                        yield ("token", text)
                    yield ("done", finish)
                    return


class CLIInferenceBackend(InferenceBackend):
    """Wraps `./src/inkling2_cli` with Steam Deck Wave-5 flags (`--gpu-priority low`)."""

    def __init__(
        self,
        cli_path: str,
        model_dir: str,
        prefix_cache_dir: str = "",
        gpu_priority: str = "low",
        layers_per_submit: int = 0,
        extra_args: Optional[List[str]] = None,
    ) -> None:
        self.cli_path = cli_path
        self.model_dir = model_dir
        self.prefix_cache_dir = prefix_cache_dir
        self.gpu_priority = gpu_priority
        self.layers_per_submit = layers_per_submit
        self.extra_args = list(extra_args or [])

    def build_command(
        self,
        prompt_file: str,
        max_tokens: int,
        temperature: float,
        loop_passes: int,
        ephemeral: bool,
        image_urls: Optional[List[str]] = None,
    ) -> List[str]:
        cmd = [
            self.cli_path,
            "--model-dir", self.model_dir,
            "--prompt-file", prompt_file,
            "--max-tokens", str(max_tokens),
            "--temp", f"{temperature:.4f}",
            "--loop-passes", str(loop_passes),
            "--gpu-priority", self.gpu_priority,
            "--raw-output",
        ]
        if self.layers_per_submit > 0:
            cmd.extend(["--layers-per-submit", str(self.layers_per_submit)])
        if self.prefix_cache_dir and not ephemeral:
            cmd.extend(["--prefix-cache", self.prefix_cache_dir])
        if image_urls:
            cmd.extend(["--vision", "1", "--image", image_urls[0]])
        cmd.extend(self.extra_args)
        return cmd

    def stream_completion(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        loop_passes: int,
        ephemeral: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[str, str]]:
        tmp_path: Optional[str] = None
        proc: Optional[subprocess.Popen] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix="exl3deck_prompt_", suffix=".txt", delete=False
            ) as tf:
                tmp_path = tf.name
                os.chmod(tmp_path, 0o600)
                tf.write(prompt)

            cmd = self.build_command(tmp_path, max_tokens, temperature, loop_passes, ephemeral)
            yield ("prefill_start", "")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                start_new_session=True,
            )
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_and_reap(proc)
                    return
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                chunk = os.read(fd, 256)
                if not chunk:
                    break
                text = dec.decode(chunk, final=False)
                if text:
                    yield ("token", text)
            tail = dec.decode(b"", final=True)
            if tail:
                yield ("token", tail)
            rc = proc.wait(timeout=30)
            yield ("done", "stop" if rc == 0 else "error")
        finally:
            if proc is not None:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except OSError:
                    pass
                _terminate_and_reap(proc)
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


class Exl3DeckServerState:
    """Thread-safe shared state for HTTP server (compactor, lock, backend, stats)."""

    def __init__(
        self,
        backend: InferenceBackend,
        model_id: str = "inkling-2-mini-exl3",
        compaction_config: Optional[CompactionConfig] = None,
        heartbeat_interval_s: float = 0.5,
        gpu_priority: str = "low",
        max_inflight: int = 8,
    ) -> None:
        self.backend = backend
        self.model_id = model_id
        self.compactor = StickySawtoothCompactor(compaction_config)
        self.heartbeat_interval_s = max(0.05, float(heartbeat_interval_s))
        self.gpu_priority = gpu_priority
        self.infer_lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.inflight_sem = threading.BoundedSemaphore(max(1, int(max_inflight)))
        self.requests_total = 0
        self.ephemeral_requests = 0
        self.last_compaction_stats: Optional[CompactionStats] = None


def make_handler(state: Exl3DeckServerState):
    class Exl3DeckHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, fmt: str, *args: Any) -> None:
            if os.environ.get("EXL3DECK_VERBOSE") == "1":
                super().log_message(fmt, *args)

        def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                with state.stats_lock:
                    req_tot = state.requests_total
                    eph_tot = state.ephemeral_requests
                    comp_tel = dict(state.compactor.telemetry)
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": state.model_id,
                        "gpu_priority": state.gpu_priority,
                        "mem_available_mib": read_mem_available_mib(
                            state.compactor.config.proc_meminfo_path
                        ),
                        "requests_total": req_tot,
                        "ephemeral_requests": eph_tot,
                        "compaction": comp_tel,
                    },
                )
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.model_id,
                                "object": "model",
                                "owned_by": "exl3deck",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})
                return

            if not state.inflight_sem.acquire(blocking=False):
                self._send_json(429, {"error": {"message": "Too many concurrent requests"}})
                return

            try:
                self._handle_chat_completions()
            finally:
                state.inflight_sem.release()

        def _handle_chat_completions(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
                return
            if length <= 0 or length > 16 * 1024 * 1024:
                self._send_json(400, {"error": {"message": "Body size out of bounds"}})
                return

            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            if not isinstance(body, dict):
                self._send_json(400, {"error": {"message": "Request body must be a JSON object"}})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list of objects"}})
                return

            stream = bool(body.get("stream", False))
            raw_max_tok = body.get("max_tokens")
            if raw_max_tok is None:
                max_tokens = 1024
            else:
                if isinstance(raw_max_tok, bool):
                    self._send_json(400, {"error": {"message": "`max_tokens` must be an integer"}})
                    return
                try:
                    max_tokens = max(1, min(int(raw_max_tok), 32768))
                except (TypeError, ValueError):
                    self._send_json(400, {"error": {"message": "`max_tokens` must be an integer"}})
                    return

            raw_temp = body.get("temperature")
            if raw_temp is None:
                temperature = 0.0
            else:
                if isinstance(raw_temp, bool):
                    self._send_json(400, {"error": {"message": "`temperature` must be a finite number >= 0"}})
                    return
                try:
                    temperature = float(raw_temp)
                except (TypeError, ValueError):
                    self._send_json(400, {"error": {"message": "`temperature` must be a finite number >= 0"}})
                    return
                if not math.isfinite(temperature) or temperature < 0.0:
                    self._send_json(400, {"error": {"message": "`temperature` must be a finite number >= 0"}})
                    return

            loop_passes, effort_label = map_reasoning_effort(body.get("reasoning_effort"))
            ephemeral = is_ephemeral_utility_request(body, messages)

            with state.infer_lock:
                with state.stats_lock:
                    state.requests_total += 1
                    if ephemeral:
                        state.ephemeral_requests += 1
                if ephemeral:
                    effective_messages = list(messages)
                    c_stats = CompactionStats(
                        input_tokens=sum(len(message_text(m)) // 4 for m in messages),
                        output_tokens=sum(len(message_text(m)) // 4 for m in messages),
                    )
                else:
                    effective_messages, c_stats = state.compactor.compact(messages)
                    with state.stats_lock:
                        state.last_compaction_stats = c_stats

                prompt = format_chat_prompt(effective_messages)
                req_images: List[str] = []
                for em in effective_messages:
                    req_images.extend(extract_image_urls(em))
                comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                if not stream:
                    parts: List[str] = []
                    finish_reason = "stop"
                    try:
                        for ev, payload in state.backend.stream_completion(
                            prompt, max_tokens, temperature, loop_passes, ephemeral
                        ):
                            if ev == "token":
                                parts.append(payload)
                            elif ev == "done":
                                finish_reason = payload or "stop"
                    except Exception as exc:
                        self._send_json(500, {"error": {"message": f"Backend inference error: {exc}"}})
                        return

                    text_out = "".join(parts)
                    comp_toks = max(1, len(text_out) // 4) if text_out else 0
                    self._send_json(
                        200,
                        {
                            "id": comp_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": state.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": text_out},
                                    "finish_reason": finish_reason,
                                }
                            ],
                            "usage": {
                                "prompt_tokens": c_stats.output_tokens,
                                "completion_tokens": comp_toks,
                                "total_tokens": c_stats.output_tokens + comp_toks,
                            },
                            "exl3deck": {
                                "ephemeral": ephemeral,
                                "loop_passes": loop_passes,
                                "reasoning_effort": effort_label,
                                "compacted": c_stats.compacted,
                                "image_count": len(req_images),
                                "sticky_reused": c_stats.sticky_reused,
                            },
                        },
                    )
                    return

                # Streaming SSE mode with 0.5s prefill progress heartbeats & full disconnect reaping
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                ev_q: "queue.Queue[Optional[Tuple[str, str]]]" = queue.Queue()
                cancel_event = threading.Event()

                def _producer() -> None:
                    try:
                        for item in state.backend.stream_completion(
                            prompt, max_tokens, temperature, loop_passes, ephemeral, cancel_event
                        ):
                            if cancel_event.is_set():
                                break
                            ev_q.put(item)
                    except Exception as exc:
                        ev_q.put(("error", str(exc)))
                    finally:
                        ev_q.put(None)

                t = threading.Thread(target=_producer, daemon=True)
                t.start()

                first_token = False
                t0 = time.monotonic()
                finish_reason = "stop"
                err_msg: Optional[str] = None
                try:
                    while True:
                        try:
                            item = ev_q.get(timeout=state.heartbeat_interval_s)
                        except queue.Empty:
                            if not first_token:
                                elapsed = time.monotonic() - t0
                                hb = f": prefill_heartbeat elapsed_s={elapsed:.2f} loop_passes={loop_passes}\n\n"
                                self.wfile.write(hb.encode("utf-8"))
                                self.wfile.flush()
                            continue

                        if item is None:
                            break
                        ev, payload = item
                        if ev == "prefill_start":
                            continue
                        if ev == "token":
                            first_token = True
                            chunk_obj = {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": state.model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": payload},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            self.wfile.write(
                                f"data: {json.dumps(chunk_obj, separators=(',', ':'))}\n\n".encode("utf-8")
                            )
                            self.wfile.flush()
                        elif ev == "done":
                            finish_reason = payload or "stop"
                        elif ev == "error":
                            finish_reason = "error"
                            err_msg = payload

                    final_obj: Dict[str, Any] = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    if err_msg:
                        final_obj["error"] = {"message": err_msg}
                    self.wfile.write(
                        f"data: {json.dumps(final_obj, separators=(',', ':'))}\n\n".encode("utf-8")
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    cancel_event.set()
                finally:
                    cancel_event.set()
                    t.join(timeout=10.0)

    return Exl3DeckHandler


def create_server(host: str, port: int, state: Exl3DeckServerState) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    srv.request_queue_size = 16
    return srv


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="exl3deck OpenAI-compatible HTTP/SSE server for Steam Deck OLED")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cli", default="./src/inkling2_cli", help="Path to inkling2_cli binary")
    ap.add_argument("--model-dir", required=True, help="Path to grant-ai/Inkling-2-Mini-EXL3 directory")
    ap.add_argument("--model-id", default="inkling-2-mini-exl3")
    ap.add_argument("--prefix-cache", default="", help="IK2PFX03 prefix cache directory")
    ap.add_argument("--gpu-priority", default="low", choices=["very_low", "low", "normal", "high"])
    ap.add_argument("--layers-per-submit", type=int, default=0)
    ap.add_argument("--persistent-daemon", action="store_true", help="Keep one resident C11 --agent-jsonl daemon alive in GTT")
    ap.add_argument("--max-inflight", type=int, default=1)
    ap.add_argument("--compact-start", type=int, default=12288)
    ap.add_argument("--compact-target", type=int, default=8192)
    ap.add_argument("--protect-tail", type=int, default=4096)
    ap.add_argument("--heartbeat-s", type=float, default=0.5)
    args = ap.parse_args(argv)

    if args.persistent_daemon:
        backend: InferenceBackend = PersistentAgentJSONLBackend(
            cli_path=args.cli,
            model_dir=args.model_dir,
            prefix_cache_dir=args.prefix_cache,
            gpu_priority=args.gpu_priority,
            layers_per_submit=args.layers_per_submit,
        )
    else:
        backend = CLIInferenceBackend(
            cli_path=args.cli,
            model_dir=args.model_dir,
            prefix_cache_dir=args.prefix_cache,
            gpu_priority=args.gpu_priority,
            layers_per_submit=args.layers_per_submit,
        )
    cfg = CompactionConfig(
        compact_start=args.compact_start,
        compact_target=args.compact_target,
        protect_tail=args.protect_tail,
    )
    state = Exl3DeckServerState(
        backend=backend,
        model_id=args.model_id,
        compaction_config=cfg,
        heartbeat_interval_s=args.heartbeat_s,
        gpu_priority=args.gpu_priority,
        max_inflight=args.max_inflight,
    )
    srv = create_server(args.host, args.port, state)
    print(
        f"[exl3deck_serve] Listening on http://{args.host}:{args.port} "
        f"(model={args.model_id}, gpu_priority={args.gpu_priority}, "
        f"sawtooth={args.compact_start}/{args.compact_target}/{args.protect_tail})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if hasattr(backend, "close"):
            backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
