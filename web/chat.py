#!/usr/bin/env python3
"""Private loopback bridge for a dedicated llama-server with a single GGUF LoRA."""

import argparse
import http.client
import json
import math
import os
import select
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--port", default=8790, type=int)
parser.add_argument("--backend", default=8791, type=int)
parser.add_argument("--model", required=True)
parser.add_argument("--adapter", required=True, help="Expected GGUF adapter filename")
args = parser.parse_args()
if args.port == args.backend:
    parser.error("Use distinct ports")
lock = threading.Lock()
headers = {"Content-Type": "application/json"}
if os.environ.get("CHIMERA_KEY"):
    headers["Authorization"] = "Bearer " + os.environ["CHIMERA_KEY"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()


def error_text(body):
    try:
        e = json.loads(body)["error"]
        return str(e.get("message", e) if isinstance(e, dict) else e)[:600]
    except Exception:
        return body.decode(errors="replace")[:350]


def call(route, data=None, stream=False):
    conn = http.client.HTTPConnection(
        "127.0.0.1", args.backend, timeout=600 if stream else 10
    )
    try:
        conn.request(
            "GET" if data is None else "POST",
            route,
            None if data is None else encode(data),
            headers,
        )
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError(
                f"llama-server {res.status} · " + error_text(res.read(65536))
            )
        if stream:
            return conn, res
        raw = res.read()
        return json.loads(raw) if raw else {}
    except Exception:
        conn.close()
        raise
    finally:
        if not stream:
            conn.close()


def status():
    ids = [m["id"] for m in call("/v1/models")["data"]]
    require(ids == [args.model], f"Ожидается {args.model}, загружено {ids}")
    items = call("/lora-adapters")
    require(
        isinstance(items, list) and len(items) == 1, "Нужен один загруженный GGUF LoRA"
    )
    a = items[0]
    name = Path(a["path"]).name
    require(name == Path(args.adapter).name, "Другой адаптер · " + name)
    return dict(
        model=args.model,
        adapter=name,
        id=int(a["id"]),
        scale=round(float(a["scale"]), 6),
    )


def payload(d):
    require(type(d) is dict, "Некорректный запрос")
    msgs = d["messages"]
    require(type(msgs) is list and 0 < len(msgs) <= 2048, "Ошибка длины диалога")
    clean = []
    for i, m in enumerate(msgs):
        role = m["role"]
        require(
            role in ("user", "assistant", "system") and (role != "system" or i == 0),
            "Ошибка роли",
        )
        require(isinstance(m["content"], str), "Требуется текст")
        clean.append(dict(role=role, content=m["content"]))
    require(clean[-1]["role"] == "user", "Последняя реплика должна быть от Лёши")
    opts = d["options"]
    request = dict(
        model=args.model,
        messages=clean,
        stream=True,
        cache_prompt=False,
        chat_template_kwargs={"enable_thinking": False},
        stream_options={"include_usage": True},
    )
    for k, lo, hi, tp in [
        ("temperature", 0, 2, float),
        ("top_p", 0.01, 1, float),
        ("top_k", 1, 512, int),
        ("repeat_penalty", 0.5, 2, float),
        ("max_tokens", 1, 32768, int),
        ("seed", 0, 2147483647, int),
        ("scale", 0, 1, float),
    ]:
        v = opts[k]
        require(
            type(v) in (int, float)
            and math.isfinite(v)
            and lo <= v <= hi
            and tp(v) == v,
            "Проверь параметр " + k,
        )
        request[k] = tp(v)
    return request


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def begin(self, mime, size=None, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def send(self, data, code=200, mime="application/json"):
        raw = data if isinstance(data, bytes) else encode(data)
        self.begin(mime, len(raw), code)
        self.wfile.write(raw)

    def check_host(self):
        host = self.headers.get("Host", "")
        if (
            host not in (f"127.0.0.1:{args.port}", f"localhost:{args.port}")
            or self.headers.get("Origin", "http://" + host) != "http://" + host
        ):
            self.send({"error": "Только локальные запросы"}, 403)
            return False
        return True

    def do_GET(self):
        if not self.check_host():
            return
        if self.path == "/status":
            try:
                self.send(status())
            except Exception as exc:
                self.send({"error": str(exc)}, 503)
            return
        asset = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/ui.js": ("ui.js", "text/javascript; charset=utf-8"),
            "/style.css": ("style.css", "text/css"),
        }.get(self.path)
        if not asset:
            return self.send({}, 404)
        raw = (root / asset[0]).read_bytes()
        if asset[0] == "ui.js":
            raw = raw.replace(b"__EVA_NAME_JSON__", encode(args.model))
        self.send(raw, mime=asset[1])

    def line(self, **values):
        self.wfile.write(encode(values) + b"\n")
        self.wfile.flush()

    def do_POST(self):
        if not self.check_host():
            return
        if (
            self.path != "/chat"
            or self.headers.get("Content-Type", "").split(";")[0] != "application/json"
        ):
            return self.send({}, 400)
        try:
            length = int(self.headers["Content-Length"])
            require(0 < length <= 4000000, "Слишком большой запрос")
            req = payload(json.loads(self.rfile.read(length)))
        except Exception as exc:
            return self.send({"error": str(exc)}, 400)
        if not lock.acquire(False):
            return self.send(
                {"error": "Уже идёт генерация. Повтори через секунду."}, 409
            )
        conn = res = None
        finished = threading.Event()
        try:
            self.begin("application/x-ndjson; charset=utf-8")
            s = status()
            scale = req.pop("scale")
            cfg = [{"id": s["id"], "scale": scale}]
            call("/lora-adapters", cfg)
            after = status()
            require(
                after["id"] == s["id"] and abs(after["scale"] - scale) < 1e-6,
                "Сервер не подтвердил коэффициент",
            )
            req["lora"] = cfg
            self.line(confirmed=after)
            conn, res = call("/v1/chat/completions", req, stream=True)
            sock = conn.sock or getattr(getattr(res.fp, "raw", None), "_sock", None)

            def watch():
                while not finished.wait(0.15):
                    try:
                        if select.select([self.connection], [], [], 0)[
                            0
                        ] and not self.connection.recv(1, socket.MSG_PEEK):
                            if sock:
                                sock.shutdown(socket.SHUT_RDWR)
                            return
                    except (OSError, ValueError):
                        return

            threading.Thread(target=watch, daemon=True).start()
            reason = None
            usage = {}
            for raw in res:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    require(reason is not None, "Поток завершился без finish_reason")
                    self.line(done=reason, usage=usage)
                    return
                obj = json.loads(data)
                if "error" in obj:
                    raise ValueError(error_text(data))
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("content"):
                        self.line(text=delta["content"])
                    reason = ch.get("finish_reason") or reason
            raise ValueError("Поток ответа прервался")
        except Exception as exc:
            try:
                self.line(error=str(exc))
            except OSError:
                pass
        finally:
            finished.set()
            if res:
                res.close()
            if conn:
                conn.close()
            lock.release()


if __name__ == "__main__":
    print(f"Eva Snapshot · http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
