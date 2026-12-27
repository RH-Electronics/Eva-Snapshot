#!/usr/bin/env python3
"""Offline Gemma 4 snapshot builder. Start with README.md."""

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import torch

from audit import audit, base_files, index, sha, write
from weights import check_q8, check_source, merge, prepare, quantize, verify_merge

ROOT = Path(__file__).resolve().parent
os.umask(0o077)
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-c", "--config", type=Path, default=ROOT / "snapshot.json")
    sub = p.add_subparsers(dest="action", required=True)
    for verb in ("doctor", "audit", "prepare", "status", "chat", "probe"):
        sub.add_parser(verb)
    for verb in ("build", "verify", "smoke", "vision"):
        s = sub.add_parser(verb)
        s.add_argument("--scale", required=True, help="0..1, up to 2 decimal places")
    opts = p.parse_args()
    if hasattr(opts, "scale"):
        need(
            re.fullmatch(r"(?:0(?:\.\d{1,2})?|1(?:\.00?)?)", opts.scale),
            "Use a decimal like 0.85 or 1.00",
        )
        opts.scale = Decimal(opts.scale)
    defaults = read(ROOT / "snapshot.example.json")
    override = read(opts.config)
    need(
        {"name", "base", "adapter", "work", "llama_cpp", "bin", "server_args"}
        <= override.keys(),
        "Fill in snapshot.json",
    )
    need(
        not set(override) - set(defaults),
        "Unknown config option(s): " + str(set(override) - set(defaults)),
    )
    c = defaults | override
    need(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", c["name"]),
        "Use a simple snapshot name",
    )
    for k in ["base", "adapter", "work", "llama_cpp", "bin", "mmproj"]:
        if c[k] is not None:
            path = Path(c[k]).expanduser()
            need(path.is_absolute(), "Use absolute path or ~/ for " + k)
            c[k] = str(path.resolve())
    work = Path(c["work"])
    for d in (ROOT, Path(c["base"]), Path(c["adapter"]), Path(c["llama_cpp"])):
        need(
            not work.is_relative_to(d) and not d.is_relative_to(work / c["name"]),
            "Keep work separate from repository and inputs",
        )
    need(
        bool(c["mmproj"]) == bool(c["mmproj_sha256"]),
        "Set both mmproj fields or neither",
    )
    need(
        sys.byteorder == "little" and 1 <= c["threads"] <= 256 and c["context"] >= 512,
        "Check platform/context/threads",
    )
    need(
        isinstance(c["base_aliases"], list)
        and all(isinstance(x, str) and x for x in c["base_aliases"]),
        "base_aliases must be a list of names",
    )
    need(
        c["web_port"] != c["llama_port"]
        and all(1024 <= c[k] <= 65535 for k in ("web_port", "llama_port")),
        "Check ports",
    )
    return opts, c, work / c["name"]


@contextmanager
def stage(dest):
    need(not os.path.lexists(dest), "Already exists, never overwriting: " + str(dest))
    tmp = Path(tempfile.mkdtemp(prefix="." + dest.name + "-partial-", dir=dest.parent))
    print("Staging", tmp, flush=True)
    try:
        yield tmp
        need(not os.path.lexists(dest), "Destination occupied")
        tmp.rename(dest)
    except BaseException:
        print("Incomplete directory retained:", tmp, file=sys.stderr)
        raise


def environment(c):
    conv = Path(c["llama_cpp"]) / "convert_hf_to_gguf.py"
    bins = Path(c["bin"])
    for p in (conv, bins / "llama-quantize", bins / "llama-server"):
        need(p.is_file(), "Missing " + str(p))
    try:
        rev = subprocess.check_output(
            ["git", "-C", c["llama_cpp"], "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        rev = "unknown"
    return dict(
        python=sys.version.split()[0],
        packages={
            x: version(x)
            for x in ("torch", "transformers", "gguf", "safetensors", "numpy")
        },
        llama_revision=rev,
        tools={
            p.name: sha(p)
            for p in (conv, bins / "llama-quantize", bins / "llama-server")
        },
    )


def require_space(d, n):
    free = shutil.disk_usage(d).free
    print(f"Free {free / 1e9:.1f} GB, estimated minimum {n / 1e9:.1f} GB")
    need(free >= n, "Insufficient free disk space")


def confirm(c, rep):
    base = Path(c["base"])
    ad = Path(c["adapter"])
    need(
        sha(ad / "adapter_model.safetensors") == rep["adapter_sha256"]
        and sha(ad / "adapter_config.json") == rep["config_sha256"],
        "PEFT changed since audit",
    )
    print("Rechecking HF fingerprint…", flush=True)
    need(
        {n: sha(base / n) for n in base_files(base, index(base))} == rep["base_files"],
        "HF changed since audit",
    )


def locked(opts, c, d):
    action = opts.action
    stock = d / "preview"
    record = d / "audit.json"
    material = {
        k: c[k]
        for k in (
            "name",
            "base",
            "adapter",
            "base_sha256",
            "base_aliases",
            "exclude_nontext",
            "expected_pairs",
        )
    }
    if action == "status":
        print(d)
        for p in sorted(d.glob("**/*.json")):
            if p.name in (
                "audit.json",
                "ready.json",
                "build.json",
                "smoke.json",
                "probe.json",
                "vision.json",
            ) and not any(x.startswith(".") for x in p.relative_to(d).parts):
                print(p.relative_to(d), read(p).get("result", "ok"))
        return
    env = environment(c)
    if action == "doctor":
        print(json.dumps(env, indent=2))
        for p in (
            Path(c["base"]) / "config.json",
            Path(c["adapter"]) / "adapter_config.json",
            Path(c["adapter"]) / "adapter_model.safetensors",
        ):
            need(p.is_file(), "Missing " + str(p))
        print("Free GB", shutil.disk_usage(d).free / 1e9)
        print("Install check OK. Run audit.")
        return
    if action == "audit":
        report = audit(c)
        report.update(inputs=material)
        if record.exists():
            need(read(record) == report, "Input change: choose a new snapshot name")
        else:
            write(record, report)
        print(
            "Text pairs:",
            report["count"],
            "Excluded:",
            len(report["excluded"]),
            "Native multiplier:",
            report["scaling"],
        )
        print("base_sha256", report["base_sha256"])
        print(
            "Lineage:",
            "pinned"
            if report["base_pinned"]
            else "UNPINNED — check training records; matching shapes and names do not prove origin",
        )
        return
    need(record.exists(), "Run audit first")
    rep = read(record)
    need(
        material == rep["inputs"],
        "Configuration differs from audit. Use a new snapshot name.",
    )
    if action == "prepare":
        confirm(c, rep)
        base = Path(c["base"])
        size = sum(
            (base / n).stat().st_size
            for n in rep["base_files"]
            if n.endswith(".safetensors")
        )
        require_space(
            d,
            int((size + 2 * rep["shape"][0] * rep["shape"][1]) * 1.8)
            + (Path(c["adapter"]) / "adapter_model.safetensors").stat().st_size * 2,
        )
        with stage(stock) as tmp:
            info = prepare(c, rep, tmp)
            info.update(
                audit=sha(record),
                env=env,
                hashes={p.name: sha(p) for p in tmp.glob("*.gguf")},
            )
            write(tmp / "ready.json", info)
        print("Preview ready. Run probe and chat. Wait for an explicit scale.")
        return
    ready = read(stock / "ready.json")
    need(ready["audit"] == sha(record), "Changed audit")
    if ready["env"] != env:
        print(
            "Warning: toolchain differs from prepare. Compare versions in ready.json."
        )
    if action in ("chat", "probe"):
        import runtime

        for n in ("stock-Q8_0.gguf", "adapter-BF16.gguf"):
            need(sha(stock / n) == ready["hashes"][n], "Changed " + n)
        if action == "chat":
            runtime.chat(c, stock)
        else:
            probe = runtime.probe(c, stock)
            probe["ready_sha256"] = sha(stock / "ready.json")
            write(d / "probe.json", probe)
            need(probe["result"] == "PASS", "Inconclusive logprobs; inspect probe.json")
        return
    factor = float(opts.scale)
    label = f"{c['name']}-{int(opts.scale * 100):03d}"
    folder = d / label
    filename = label + "-Q8_0-HeadBF16.gguf"
    if action in ("smoke", "vision"):
        import runtime

        result = read(folder / "build.json")
        need(
            result["audit"] == sha(record)
            and result["scale"] == factor
            and sha(folder / filename) == result["sha256"],
            "Final file mismatch",
        )
        if action == "vision":
            item = result["mmproj"]
            need(item, "No mmproj in build")
            mm = folder / item["filename"]
            need(sha(mm) == item["sha256"], "Changed mmproj")
            write(folder / "vision.json", runtime.vision(c, folder / filename, mm))
        else:
            write(
                folder / "smoke.json",
                runtime.smoke(c, folder / filename, result["sha256"]),
            )
        return
    confirm(c, rep)
    for n in ("stock-BF16.gguf", "adapter-BF16.gguf"):
        need(sha(stock / n) == ready["hashes"][n], "Changed " + n)
    if action == "build":
        if c["mmproj"]:
            need(
                c["mmproj_sha256"] and sha(Path(c["mmproj"])) == c["mmproj_sha256"],
                "Verify the original mmproj before build",
            )
        require_space(
            d,
            int((stock / "stock-BF16.gguf").stat().st_size * 1.65)
            + (Path(c["mmproj"]).stat().st_size if c["mmproj"] else 0),
        )
        with stage(folder) as tmp:
            merged = merge(c, rep, stock, tmp, factor)
            stats = verify_merge(c, rep, stock, merged, factor)
            target = tmp / filename
            info = quantize(c, merged, target, tmp / "quantize.log")
            info.update(
                audit=sha(record),
                scale=factor,
                native_scaling=rep["scaling"],
                base_sha256=rep["base_sha256"],
                adapter_sha256=rep["adapter_sha256"],
                filename=filename,
                sha256=sha(target),
                bytes=target.stat().st_size,
                merged_sha256=sha(merged),
                merge=stats,
                env=env,
                mmproj=None,
            )
            if c["mmproj"]:
                m = Path(c["mmproj"])
                need(
                    c["mmproj_sha256"] and sha(m) == c["mmproj_sha256"],
                    "Provide matching original mmproj SHA-256",
                )
                dest = tmp / ("mmproj-" + label + ".gguf")
                shutil.copyfile(m, dest)
                need(sha(dest) == c["mmproj_sha256"], "mmproj copy failed")
                info["mmproj"] = {"filename": dest.name, "sha256": c["mmproj_sha256"]}
            write(tmp / "build.json", info)
            print(json.dumps(info, indent=2))
        print(
            "Weights checked:",
            folder / filename,
            "Run smoke for standalone generation.",
        )
    elif action == "verify":
        info = read(folder / "build.json")
        need(info["scale"] == factor and info["audit"] == sha(record), "Wrong build")
        merged = folder / "merged-BF16.gguf"
        need(
            sha(folder / filename) == info["sha256"]
            and sha(merged) == info["merged_sha256"],
            "Build SHA-256 mismatch",
        )
        if info["mmproj"]:
            need(
                sha(folder / info["mmproj"]["filename"]) == info["mmproj"]["sha256"],
                "mmproj mismatch",
            )
        check_source(c, rep, stock / "stock-BF16.gguf", stock / "adapter-BF16.gguf")
        print(verify_merge(c, rep, stock, merged, factor))
        print(check_q8(c, merged, folder / filename))
        print("Verification PASS")


def stop(*_):
    raise KeyboardInterrupt


def main():
    opts, c, d = options()
    os.environ.update(
        OMP_NUM_THREADS=str(c["threads"]), MKL_NUM_THREADS=str(c["threads"])
    )
    torch.set_num_threads(c["threads"])
    d.mkdir(parents=True, exist_ok=True)
    with (d / ".lock").open("a") as lock:
        if opts.action != "status":
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Snapshot busy. Stop its preview before build.")
        locked(opts, c, d)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped")
        sys.exit(130)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit("STOP: " + str(exc))
