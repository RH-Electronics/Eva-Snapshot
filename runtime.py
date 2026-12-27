"""Launch an isolated localhost-only llama-server. No connection to existing services."""

import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from audit import need

HOST = "127.0.0.1"


def free(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, port))


def stop(job):
    if job.poll() is None:
        job.terminate()
        try:
            job.wait(timeout=15)
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()


def check_flags(extra):
    allowed = {
        "-ngl",
        "--n-gpu-layers",
        "--gpu-layers",
        "--split-mode",
        "--tensor-split",
        "-t",
        "--threads",
        "-b",
        "--batch-size",
        "-ub",
        "--ubatch-size",
        "-fa",
        "--flash-attn",
        "--device",
        "--main-gpu",
        "--cache-type-k",
        "--cache-type-v",
    }
    need(isinstance(extra, list) and len(extra) % 2 == 0, "Use pairs in server_args")
    for k, v in zip(extra[::2], extra[1::2]):
        need(
            k in allowed and isinstance(v, str) and v and not v.startswith("-"),
            "Unexpected runtime flag or value " + str(k),
        )


@contextmanager
def server(c, model, adapter=None, mmproj=None):
    port = c["llama_port"]
    free(port)
    check_flags(c["server_args"])
    token = secrets.token_hex(32)

    def call(path, body=None):
        conn = http.client.HTTPConnection(HOST, port, timeout=600)
        try:
            conn.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body),
                {
                    "Authorization": "Bearer " + token,
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 503:
                raise ConnectionError("Loading")
            need(resp.status == 200, f"{resp.status} {raw[:400]!r}")
            return json.loads(raw) if raw else {}
        finally:
            conn.close()

    with tempfile.TemporaryDirectory(prefix="eva-") as tmp:
        key = Path(tmp) / "key"
        key.write_text(token + "\n")
        cmd = [
            Path(c["bin"]) / "llama-server",
            "-m",
            model,
            "--alias",
            c["name"],
            "--host",
            HOST,
            "--port",
            str(port),
            "--api-key-file",
            key,
            "--no-webui",
            "--parallel",
            "1",
            "--no-context-shift",
            "--reasoning",
            "off",
            "--reasoning-budget",
            "0",
            "--ctx-size",
            str(c["context"]),
            *c["server_args"],
        ]
        if mmproj:
            cmd += ["--mmproj", str(mmproj)]
        if adapter:
            need(
                not any(ch in str(adapter) for ch in ",:"),
                "No comma or colon in adapter path",
            )
            cmd += ["--lora-scaled", str(adapter) + ":0.00"]
        job = subprocess.Popen(cmd)
        try:
            deadline = time.monotonic() + 900
            while True:
                need(job.poll() is None, "llama-server stopped during startup")
                try:
                    if call("/health").get("status") == "ok":
                        break
                except (ConnectionError, http.client.HTTPException):
                    pass
                need(time.monotonic() < deadline, "Timeout waiting for server")
                time.sleep(0.5)
            need(
                [m["id"] for m in call("/v1/models")["data"]] == [c["name"]],
                "Unexpected model",
            )
            adapters = call("/lora-adapters")
            if adapter:
                need(
                    len(adapters) == 1
                    and Path(adapters[0]["path"]).resolve() == adapter.resolve(),
                    "Wrong adapter",
                )
            else:
                need(adapters == [], "Unexpected adapter in standalone test")
            yield job, token, call, adapters
        finally:
            stop(job)


def preview(c, d):
    return server(c, d / "stock-Q8_0.gguf", d / "adapter-BF16.gguf")


def chat(c, d):
    free(c["web_port"])
    with preview(c, d) as (job, token, _, items):
        cmd = [
            sys.executable,
            Path(__file__).parent / "web/chat.py",
            "--adapter",
            Path(items[0]["path"]).name,
            "--model",
            c["name"],
            "--backend",
            str(c["llama_port"]),
            "--port",
            str(c["web_port"]),
        ]
        bridge = subprocess.Popen(cmd, env=dict(os.environ, CHIMERA_KEY=token))
        try:
            while bridge.poll() is None and job.poll() is None:
                time.sleep(0.3)
            raise ValueError("A preview process stopped")
        finally:
            stop(bridge)


def request(c, prompt, **options):
    return dict(
        model=c["name"],
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        seed=537,
        cache_prompt=False,
        chat_template_kwargs={"enable_thinking": False},
        **options,
    )


def probe(c, d):
    results = []
    with preview(c, d) as (job, _, call, items):
        aid = items[0]["id"]
        for prompt in (
            "Продолжи фразу «Доброе утро,",
            "Напиши первое слово рассказа о Париже.",
            "A small machine is",
        ):
            runs = []
            for v in (0.0, 0.25, 0.85, 1.0, 0.0):
                cfg = [{"id": aid, "scale": v}]
                call("/lora-adapters", cfg)
                got = call("/lora-adapters")
                need(
                    len(got) == 1
                    and got[0]["id"] == aid
                    and abs(got[0]["scale"] - v) < 1e-6,
                    "Scale not applied",
                )
                res = call(
                    "/v1/chat/completions",
                    request(
                        c,
                        prompt,
                        lora=cfg,
                        max_tokens=1,
                        logprobs=True,
                        top_logprobs=20,
                    ),
                )
                logs = res["choices"][0]["logprobs"]["content"]
                need(logs, "Missing first-token logprobs. Check server/template.")
                values = {
                    str(x.get("bytes") or x["token"]): float(x["logprob"])
                    for x in logs[0]["top_logprobs"]
                }
                need(len(values) > 1, "Too few logprobs")
                runs.append(values)

            def dist(p, q):
                import math

                return sum(
                    abs(math.exp(p.get(k, -1000)) - math.exp(q.get(k, -1000)))
                    for k in p.keys() | q.keys()
                )

            diff = [dist(runs[0], r) for r in runs[1:]]
            results.append(diff)
            print("Top-20 probability differences vs 0 (0.25, 0.85, 1, 0)", diff)
    ok = any(min(row[:3]) > max(5 * row[3], 1e-6) for row in results)
    answer = dict(
        result="PASS" if ok else "INCONCLUSIVE",
        distances=results,
        scales=[0, 0.25, 0.85, 1, 0],
    )
    print(answer)
    return answer


def smoke(c, path, digest):
    with server(c, path) as (_, _, call, _):
        res = call(
            "/v1/chat/completions",
            request(
                c,
                "Сколько будет два плюс три? Дай ответ по-русски одним коротким предложением.",
                max_tokens=80,
            ),
        )
        ch = res["choices"][0]
        text = ch["message"].get("content") or ""
        if not text.strip():
            req = request(c, "Hello", max_tokens=64)
            req["temperature"] = 0.8
            ch = call("/v1/chat/completions", req)["choices"][0]
            text = ch["message"].get("content") or ""
        need(text.strip(), "Empty standalone answer")
        print("Standalone generation OK. Inspect answer:", text)
        return dict(
            result="generation only",
            sha256=digest,
            adapters=[],
            answer=text,
            finish=ch.get("finish_reason"),
        )


def vision(c, path, mmproj):
    from base64 import b64encode
    from io import BytesIO

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (720, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((60, 80, 300, 320), fill="#eb1015")
    draw.ellipse((425, 80, 665, 320), fill="#1320ed")
    buf = BytesIO()
    img.save(buf, format="PNG")
    url = "data:image/png;base64," + b64encode(buf.getvalue()).decode()
    with server(c, path, mmproj=mmproj) as (_, _, call, _):
        content = [
            dict(type="image_url", image_url=dict(url=url)),
            dict(type="text", text="Назови цвет и форму каждой фигуры слева направо."),
        ]
        answer = call("/v1/chat/completions", request(c, content, max_tokens=100))[
            "choices"
        ][0]["message"]["content"]
        need(answer and answer.strip(), "Empty vision answer")
        print("Expected red square left, blue circle right. Inspect:", answer)
        return dict(result="inspect image answer", answer=answer)
