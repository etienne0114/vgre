"""OpenAI-compatible HTTP server for a VGRE language model (``vgre serve``).

Runs entirely on the CPU with the Python standard library — no web framework.

Endpoints:

* ``GET  /health``                — liveness probe
* ``GET  /v1/models``             — the served model
* ``POST /v1/completions``        — text completion (``prompt``)
* ``POST /v1/chat/completions``   — chat (``messages``), rendered with the
  model's chat template (ChatML, Llama 3, ``[INST]``, or plain text)

Both POST endpoints accept ``max_tokens``, ``temperature``, ``top_p``,
``top_k`` (extension), ``seed`` and ``stream``. With ``"stream": true`` tokens
are sent as Server-Sent Events as soon as the engine decodes them, ending with
``data: [DONE]``. Concurrent requests are decoded together by continuous
batching: one engine thread runs a single batched forward per step for every
active request (new requests join between steps), so the weights are read once
per step for all clients. Each request's tokens are the same as if it ran alone.
"""

from __future__ import annotations

import contextlib
import json
import queue
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Iterator, List, Optional, Tuple

_END_TOKENS = ("<|im_end|>", "<|eot_id|>", "</s>", "<|end_of_text|>", "<|endoftext|>")


def render_chat(template: Optional[str], messages: List[Dict[str, str]]) -> str:
    """Render an OpenAI ``messages`` list with the model's chat-template family."""
    template = template or ""
    roles = [(str(m.get("role", "user")), str(m.get("content", ""))) for m in messages]
    if "<|im_start|>" in template and "<|im_end|>" in template:
        out = "".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in roles)
        return out + "<|im_start|>assistant\n"
    if "<|start_header_id|>" in template and "<|eot_id|>" in template:
        out = "".join(f"<|start_header_id|>{r}<|end_header_id|>\n\n{c}<|eot_id|>" for r, c in roles)
        return out + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if "[INST]" in template and "[/INST]" in template:
        system = "".join(c for r, c in roles if r == "system")
        out, first = "", True
        for r, c in roles:
            if r == "user":
                sys_block = f"<<SYS>>\n{system}\n<</SYS>>\n\n" if (first and system) else ""
                out += f"[INST] {sys_block}{c} [/INST]"
                first = False
            elif r == "assistant":
                out += f" {c} "
        return out
    lines = [f"{r}: {c}" for r, c in roles]
    return "\n".join(lines) + "\nassistant:"


class _IncrementalDecoder:
    """Turns a growing token list into text deltas without splitting UTF-8."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: List[int] = []
        self.emitted = ""

    def push(self, token: int) -> str:
        self.ids.append(token)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):        # an incomplete multi-byte character
            return ""
        delta = text[len(self.emitted):]
        self.emitted = text
        return delta

    def flush(self) -> str:
        """Whatever is still held back (e.g. a byte sequence that never completed)."""
        text = self.tok.decode(self.ids)
        delta = text[len(self.emitted):]
        self.emitted = text
        return delta


class _BatchEngine:
    """Runs every request through one continuous batch on a dedicated thread."""

    def __init__(self, lm):
        self.batch = lm.batch()
        self.cv = threading.Condition()
        self.incoming: list = []      # (prompt ids, kwargs, queue, handle)
        self.cancels: list = []       # handles of abandoned requests
        self.queues: Dict[int, "queue.Queue"] = {}
        self.thread = threading.Thread(target=self._run, name="vgre-batch", daemon=True)
        self.thread.start()

    def submit(self, ids: List[int], kwargs: dict) -> Iterator[int]:
        q: "queue.Queue" = queue.Queue()
        handle = {"rid": None, "done": False, "accepted": threading.Event(), "error": None}
        with self.cv:
            self.incoming.append((ids, kwargs, q, handle))
            self.cv.notify()
        handle["accepted"].wait()            # admission result: raise invalid requests here
        if handle["error"] is not None:
            raise handle["error"]
        return self._tokens(q, handle)

    def _tokens(self, q, handle) -> Iterator[int]:
        try:
            while True:
                item = q.get()
                if item is None:
                    handle["done"] = True
                    return
                if isinstance(item, Exception):
                    handle["done"] = True
                    raise item
                yield item
        finally:
            if not handle["done"]:            # the consumer stopped early → cancel
                with self.cv:
                    self.cancels.append(handle)
                    self.cv.notify()

    def _run(self) -> None:
        while True:
            with self.cv:
                while not self.incoming and not self.cancels and self.batch.active == 0:
                    self.cv.wait()
                incoming, self.incoming = self.incoming, []
                cancels, self.cancels = self.cancels, []
            for ids, kwargs, q, handle in incoming:
                try:
                    rid = self.batch.add(ids, **kwargs)
                except Exception as exc:  # invalid request → that client only
                    handle["error"] = exc
                    handle["accepted"].set()
                    continue
                handle["rid"] = rid
                self.queues[rid] = q
                handle["accepted"].set()
            for handle in cancels:
                rid = handle["rid"]
                if rid is not None and self.queues.pop(rid, None) is not None:
                    self.batch.cancel(rid)
            if self.batch.active == 0:
                continue
            try:
                events = self.batch.step()
            except Exception as exc:  # engine failure → fail the in-flight requests
                for rid, q in list(self.queues.items()):
                    self.batch.cancel(rid)
                    q.put(RuntimeError(f"generation failed: {exc}"))
                self.queues.clear()
                continue
            for rid, token, finished in events:
                q = self.queues.get(rid)
                if q is None:
                    continue
                if token >= 0:
                    q.put(token)
                if finished:
                    q.put(None)
                    del self.queues[rid]


class ModelServer:
    """Owns the model, its tokenizer and the decoding engine."""

    def __init__(self, lm, tokenizer, model_name: str, defaults: Optional[dict] = None):
        self.lm = lm
        self.tok = tokenizer
        self.model_name = model_name
        self.defaults = dict(defaults or {})
        self.lock = threading.Lock()     # serializes requests only without batching
        self.created = int(time.time())
        self.stop_ids = []
        special = getattr(tokenizer, "special_id", None)
        if special is not None:
            for name in _END_TOKENS:
                sid = special(name)
                if sid is not None and sid >= 0:
                    self.stop_ids.append(int(sid))
        # Continuous batching when the native library provides it; otherwise
        # requests take turns on the model.
        self.engine = None
        try:
            self.engine = _BatchEngine(lm)
        except (AttributeError, RuntimeError):
            self.engine = None

    def request_slot(self):
        """Context for one request: free with batching, the model lock without."""
        return contextlib.nullcontext() if self.engine is not None else self.lock

    # ── request → generation ────────────────────────────────────────────────
    def _params(self, body: dict) -> dict:
        d = self.defaults

        def pick(key, cast, default):
            value = body.get(key, d.get(key, default))
            return default if value is None else cast(value)

        params = {
            "max_tokens": pick("max_tokens", int, 128),
            "temperature": pick("temperature", float, 0.7),
            "top_p": pick("top_p", float, 0.95),
            "top_k": pick("top_k", int, 40),
            "repetition_penalty": pick("repetition_penalty", float, 1.1),
            "seed": pick("seed", int, 0),
        }
        if params["max_tokens"] <= 0:
            raise ValueError("max_tokens must be positive")
        if params["temperature"] < 0 or not (0 < params["top_p"] <= 1):
            raise ValueError("temperature must be >= 0 and top_p in (0, 1]")
        return params

    def tokens(self, prompt: str, params: dict) -> Tuple[List[int], Iterator[int]]:
        ids = self.tok.encode(prompt) or [0]
        # OpenAI semantics: temperature 0 is greedy decoding. (The engine treats
        # temperature<=0 with top-k/top-p filters as filtered sampling at T=1.)
        greedy = params["temperature"] == 0
        if self.engine is not None:
            return ids, self.engine.submit(ids, dict(
                n_new=params["max_tokens"], temperature=params["temperature"],
                top_k=0 if greedy else params["top_k"], top_p=1.0 if greedy else params["top_p"],
                repetition_penalty=params["repetition_penalty"], seed=params["seed"],
                stop_ids=self.stop_ids))
        stream = self.lm.stream(
            ids, n_new=params["max_tokens"], temperature=params["temperature"],
            top_k=0 if greedy else params["top_k"], top_p=1.0 if greedy else params["top_p"],
            repetition_penalty=params["repetition_penalty"], seed=params["seed"],
            stop_ids=self.stop_ids)
        return ids, stream

    def chat_prompt(self, body: dict) -> str:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        return render_chat(getattr(self.lm, "_gguf_chat_template", None), messages)


def _make_handler(server: ModelServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "vgre-serve"

        def log_message(self, fmt, *args):  # quiet by default; one line per request
            pass

        # ── helpers ─────────────────────────────────────────────────────────
        def _json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
            self._json(status, {"error": {"message": message, "type": kind}})

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            body = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            return body

        def _sse(self, payload) -> None:
            data = payload if isinstance(payload, str) else json.dumps(payload)
            chunk = f"data: {data}\n\n".encode("utf-8")
            self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
            self.wfile.flush()

        # ── routes ──────────────────────────────────────────────────────────
        def do_GET(self):  # noqa: N802 (http.server naming)
            if self.path == "/health":
                return self._json(HTTPStatus.OK, {"status": "ok"})
            if self.path == "/v1/models":
                return self._json(HTTPStatus.OK, {"object": "list", "data": [{
                    "id": server.model_name, "object": "model",
                    "created": server.created, "owned_by": "vgre"}]})
            return self._error(HTTPStatus.NOT_FOUND, f"no route for GET {self.path}")

        def do_POST(self):  # noqa: N802
            chat = self.path == "/v1/chat/completions"
            if not chat and self.path != "/v1/completions":
                return self._error(HTTPStatus.NOT_FOUND, f"no route for POST {self.path}")
            try:
                body = self._body()
                params = server._params(body)
                if chat:
                    prompt = server.chat_prompt(body)
                else:
                    prompt = body.get("prompt")
                    if isinstance(prompt, list):
                        prompt = "".join(str(p) for p in prompt)
                    if not isinstance(prompt, str):
                        raise ValueError("prompt must be a string")
            except (ValueError, json.JSONDecodeError) as exc:
                return self._error(HTTPStatus.BAD_REQUEST, str(exc))

            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
            created = int(time.time())
            obj = "chat.completion" if chat else "text_completion"
            with server.request_slot():
                try:
                    prompt_ids, stream = server.tokens(prompt, params)
                except Exception as exc:  # engine refused the request
                    return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                dec = _IncrementalDecoder(server.tok)
                n_out = 0
                finish = "length"
                if body.get("stream"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    try:
                        if chat:
                            self._sse({"id": rid, "object": "chat.completion.chunk", "created": created,
                                       "model": server.model_name, "choices": [{
                                           "index": 0, "delta": {"role": "assistant"},
                                           "finish_reason": None}]})
                        for token in stream:
                            n_out += 1
                            if token in server.stop_ids:
                                finish = "stop"
                                break
                            delta = dec.push(token)
                            if not delta:
                                continue
                            if chat:
                                choice = {"index": 0, "delta": {"content": delta}, "finish_reason": None}
                                self._sse({"id": rid, "object": "chat.completion.chunk",
                                           "created": created, "model": server.model_name,
                                           "choices": [choice]})
                            else:
                                self._sse({"id": rid, "object": obj, "created": created,
                                           "model": server.model_name, "choices": [{
                                               "index": 0, "text": delta, "finish_reason": None}]})
                        tail = dec.flush()
                        if tail:
                            if chat:
                                self._sse({"id": rid, "object": "chat.completion.chunk",
                                           "created": created, "model": server.model_name,
                                           "choices": [{"index": 0, "delta": {"content": tail},
                                                        "finish_reason": None}]})
                            else:
                                self._sse({"id": rid, "object": obj, "created": created,
                                           "model": server.model_name, "choices": [{
                                               "index": 0, "text": tail, "finish_reason": None}]})
                        final = ({"index": 0, "delta": {}, "finish_reason": finish} if chat
                                 else {"index": 0, "text": "", "finish_reason": finish})
                        self._sse({"id": rid, "object": "chat.completion.chunk" if chat else obj,
                                   "created": created, "model": server.model_name, "choices": [final]})
                        self._sse("[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        stream.close()      # client went away → stop decoding
                    return None

                text_ids: List[int] = []
                for token in stream:
                    n_out += 1
                    if token in server.stop_ids:
                        finish = "stop"
                        break
                    text_ids.append(token)
                text = server.tok.decode(text_ids)
            usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": n_out,
                     "total_tokens": len(prompt_ids) + n_out}
            choice = ({"index": 0, "message": {"role": "assistant", "content": text},
                       "finish_reason": finish} if chat
                      else {"index": 0, "text": text, "finish_reason": finish})
            return self._json(HTTPStatus.OK, {"id": rid, "object": obj, "created": created,
                                              "model": server.model_name, "choices": [choice],
                                              "usage": usage})

    return Handler


def serve(lm, tokenizer, model_name: str, host: str = "127.0.0.1", port: int = 8000,
          defaults: Optional[dict] = None, ready=None) -> ThreadingHTTPServer:
    """Build the HTTP server (call ``serve_forever()`` on the result).

    ``ready``, if given, is called with the bound ``(host, port)`` — useful when
    ``port=0`` picks a free port.
    """
    state = ModelServer(lm, tokenizer, model_name, defaults)
    httpd = ThreadingHTTPServer((host, port), _make_handler(state))
    httpd.daemon_threads = True
    if ready is not None:
        ready(httpd.server_address[:2])
    return httpd
