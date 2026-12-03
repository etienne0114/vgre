"""Token streaming (LanguageModel.stream) and the OpenAI-compatible server.

* stream() yields exactly the tokens generate() returns (greedy and sampled),
  honours stop ids, and can be abandoned early.
* `vgre serve`'s HTTP API: /health, /v1/models, /v1/completions and
  /v1/chat/completions, both buffered and streamed (SSE); streamed text equals
  the buffered text; malformed requests get OpenAI-style 400 errors.

Runs offline against a small randomly initialised byte-level model.
"""
import json
import os
import sys
import threading
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bindings", "python"))

import vgre  # noqa: E402
from vgre.server import render_chat, serve  # noqa: E402

if not vgre.NATIVE_AVAILABLE:
    print("SKIP: native library not available")
    sys.exit(77)


class ByteTok:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")

    def special_id(self, _name):
        return -1


def check(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)


lm = vgre.LanguageModel(vocab=256, n_layer=2, d_model=64, n_head=4, max_seq=256, seed=7)
prompt = list(b"the virtual gpu ")

# ── stream() == generate() ───────────────────────────────────────────────────
for kw in ({"temperature": 0.0}, {"temperature": 0.9, "top_k": 20, "top_p": 0.9, "seed": 3}):
    ref = lm.generate(prompt, n_new=24, **kw)[len(prompt):]
    got = list(lm.stream(prompt, n_new=24, **kw))
    check(got == ref, f"stream {kw} must equal generate: {got} vs {ref}")

# Stop ids end generation right after the stop token.
full = lm.generate(prompt, n_new=24, temperature=0.0)[len(prompt):]
stop = full[5]
got = list(lm.stream(prompt, n_new=24, temperature=0.0, stop_ids=[stop]))
check(got == full[:full.index(stop) + 1], "stream must stop at the first stop id")

# Abandoning the generator stops decoding cleanly.
it = lm.stream(prompt, n_new=200, temperature=0.0)
first = [next(it) for _ in range(3)]
it.close()
check(first == full[:3], "early tokens must match")

# ── chat rendering ───────────────────────────────────────────────────────────
msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
check(render_chat("<|im_start|>x<|im_end|>", msgs).endswith("<|im_start|>assistant\n"), "ChatML")
check("<|start_header_id|>user<|end_header_id|>" in
      render_chat("<|start_header_id|><|eot_id|>", msgs), "Llama 3")
check(render_chat("[INST] [/INST]", msgs).startswith("[INST] <<SYS>>\nbe brief"), "[INST]")
check(render_chat(None, msgs).endswith("assistant:"), "plain fallback")

# ── HTTP server ──────────────────────────────────────────────────────────────
addr = {}
httpd = serve(lm, ByteTok(), "tiny", host="127.0.0.1", port=0,
              defaults={"temperature": 0.0, "max_tokens": 16, "repetition_penalty": 1.0},
              ready=lambda a: addr.update(host=a[0], port=a[1]))
thread = threading.Thread(target=httpd.serve_forever, daemon=True)
thread.start()
base = f"http://{addr['host']}:{addr['port']}"


def get(path):
    with urllib.request.urlopen(base + path, timeout=60) as r:
        return r.status, json.loads(r.read())


def post(path, body, raw=False):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
        return r.status, r.headers.get("Content-Type"), (data if raw else json.loads(data))


def sse_events(data):
    events = [line[len("data: "):] for line in data.decode().split("\n") if line.startswith("data: ")]
    check(events and events[-1] == "[DONE]", "stream must end with [DONE]")
    return [json.loads(e) for e in events[:-1]]


try:
    status, body = get("/health")
    check(status == 200 and body == {"status": "ok"}, "health")
    status, body = get("/v1/models")
    check(body["data"][0]["id"] == "tiny", "models")

    # completions: buffered vs streamed (greedy → identical)
    _, _, comp = post("/v1/completions", {"prompt": "the virtual gpu ", "max_tokens": 16})
    text = comp["choices"][0]["text"]
    check(text == ByteTok().decode(full[:16]), f"completion text matches generate(): {text!r} vs {ByteTok().decode(full[:16])!r} usage={comp['usage']}")
    check(comp["usage"]["completion_tokens"] == 16 and comp["usage"]["prompt_tokens"] == len(prompt),
          "usage counts")
    _, ctype, raw = post("/v1/completions", {"prompt": "the virtual gpu ", "max_tokens": 16,
                                             "stream": True}, raw=True)
    check(ctype == "text/event-stream", "SSE content type")
    events = sse_events(raw)
    check("".join(e["choices"][0]["text"] for e in events) == text, "streamed text == buffered text")
    check(events[-1]["choices"][0]["finish_reason"] == "length", "finish_reason")

    # chat completions
    chat_body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 12}
    _, _, chat = post("/v1/chat/completions", chat_body)
    msg = chat["choices"][0]["message"]
    check(msg["role"] == "assistant" and isinstance(msg["content"], str), "chat message")
    _, _, raw = post("/v1/chat/completions", dict(chat_body, stream=True), raw=True)
    events = sse_events(raw)
    check(events[0]["choices"][0]["delta"].get("role") == "assistant", "first chat chunk has role")
    streamed = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
    check(streamed == msg["content"], "streamed chat == buffered chat")

    # errors
    for bad in ({"prompt": 5}, {"prompt": "x", "max_tokens": 0}, {"messages": []}):
        path = "/v1/chat/completions" if "messages" in bad else "/v1/completions"
        try:
            post(path, bad)
            check(False, f"{bad} must be rejected")
        except urllib.error.HTTPError as e:
            check(e.code == 400 and "error" in json.loads(e.read()), f"{bad} → 400 error body")
finally:
    httpd.shutdown()
    httpd.server_close()
    lm.close()

print("PASS: token streaming + OpenAI-compatible server")
