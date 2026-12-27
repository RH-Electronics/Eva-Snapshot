"""CPU block merge of checked dense Gemma 4 GGUF weights, one final Q8_0 pass."""

import math
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open

from audit import EMB, index, make_adapter, materialize, need, sha, tensor

HEAD = "output.weight"
TOK = "token_embd.weight"


def table(p):
    r = gguf.GGUFReader(str(p))
    ts = {t.name: t for t in r.tensors}
    need(
        len(ts) == len(r.tensors)
        and r.fields["general.architecture"].contents() == "gemma4",
        "Unexpected GGUF " + str(p),
    )
    return r, ts


def same(a, b):
    a, b = (x.view(np.uint8).reshape(-1) for x in (a, b))
    n = 8 << 20
    return len(a) == len(b) and all(
        np.array_equal(a[i : i + n], b[i : i + n]) for i in range(0, len(a), n)
    )


def bits(t):
    return t.contiguous().view(torch.uint8).numpy()


def fp(t, rows=slice(None)):
    need(t.tensor_type.name == "BF16", t.name + " must be BF16")
    return (
        torch.from_numpy(t.data[rows].copy().view(np.int16))
        .view(torch.bfloat16)
        .float()
    )


def logits_head(t, ref):
    need(
        t.tensor_type.name == "BF16"
        and tuple(t.shape) == tuple(ref.shape[::-1])
        and same(t.data, bits(ref)),
        "Original head mismatch",
    )


def run(argv, log):
    print("Starting", argv[0], "log:", log, flush=True)
    with log.open("wb") as f:
        subprocess.run(
            list(map(str, argv)), stdout=f, stderr=subprocess.STDOUT, check=True
        )


def reference(c):
    base = Path(c["base"])
    return tensor(base / index(base)[EMB], EMB)


def check_source(c, rep, bf, adapter):
    base = Path(c["base"])
    idx = index(base)
    ref = tensor(base / idx[EMB], EMB)
    rb, b = table(bf)
    need("tokenizer.chat_template" in rb.fields, "Missing GGUF chat template")
    logits_head(b[HEAD], ref)
    logits_head(b[TOK], ref)
    ra, a = table(adapter)
    need(
        ra.fields["general.type"].contents() == "adapter"
        and ra.fields["adapter.type"].contents() == "lora"
        and math.isclose(
            ra.fields["adapter.lora.alpha"].contents(), rep["alpha"], rel_tol=1e-6
        ),
        "Bad LoRA metadata",
    )
    need(
        set(a) == {k + ".lora_" + l for k in rep["pairs"] for l in "ab"},
        "LoRA keys differ",
    )
    with safe_open(
        str(Path(c["adapter"]) / "adapter_model.safetensors"), framework="pt"
    ) as f:
        for k, p in rep["pairs"].items():
            need(k in b, "GGUF missing " + k)
            w = tensor(base / idx[p["hf"]], p["hf"])
            need(
                b[k].tensor_type.name == "BF16"
                and tuple(b[k].shape) == tuple(w.shape[::-1])
                and same(b[k].data, bits(w)),
                "Projection layout changed " + k,
            )
            for l in "AB":
                t = a[k + ".lora_" + l.lower()]
                v = f.get_tensor(p[l]).bfloat16()
                need(
                    t.tensor_type.name == "BF16"
                    and tuple(t.shape) == tuple(v.shape[::-1])
                    and same(t.data, bits(v)),
                    "Converted adapter mismatch " + k,
                )


def check_q8(c, bf, q8):
    rb, b = table(bf)
    rq, q = table(q8)
    need(set(b) == set(q), "Quantized keys differ")
    logits_head(q[HEAD], reference(c))
    for k, v in rb.fields.items():
        if k.startswith(("tokenizer.", "gemma4.")):
            other = rq.fields.get(k)
            need(
                other is not None
                and v.types == other.types
                and len(v.parts) == len(other.parts),
                "Metadata changed " + k,
            )

            def raw(r, x):
                start = int(x.parts[0].ctypes.data - r.data.ctypes.data)
                stop = (
                    int(x.parts[-1].ctypes.data - r.data.ctypes.data)
                    + x.parts[-1].nbytes
                )
                return r.data[start:stop]

            need(same(raw(rb, v), raw(rq, other)), "Metadata changed " + k)
    worst = 0.0
    for k, t in q.items():
        u = b[k]
        need(tuple(t.shape) == tuple(u.shape), "Wrong GGUF shape " + k)
        if k == HEAD:
            continue
        if len(t.shape) == 2 and u.tensor_type.name == "BF16":
            need(t.tensor_type.name == "Q8_0", "Expected Q8_0 " + k)
            rows = np.linspace(0, int(t.shape[1]) - 1, 16, dtype=int)
            v = gguf.dequantize(np.ascontiguousarray(t.data[rows]), t.tensor_type)
            w = fp(u, rows).numpy()
            rel = float(
                np.sqrt(
                    np.sum((v - w) ** 2, dtype=np.float64)
                    / max(1e-30, np.sum(w**2, dtype=np.float64))
                )
            )
            need(rel < 0.03, f"Check sampled Q8 error {k}: {rel}")
            worst = max(worst, rel)
        else:
            need(
                t.tensor_type.name == "F32" and same(t.data, u.data),
                "Unexpected residual tensor " + k,
            )
    counts = Counter(t.tensor_type.name for t in q.values())
    need(
        counts["BF16"] == 1 and q[TOK].tensor_type.name == "Q8_0",
        "Invalid mixed quantization",
    )
    return dict(
        inventory=dict(counts),
        max_sampled_relative_error=worst,
        original_BF16_head=True,
    )


def quantize(c, bf, q, log):
    run(
        [
            Path(c["bin"]) / "llama-quantize",
            "--leave-output-tensor",
            bf,
            q,
            "Q8_0",
            c["threads"],
        ],
        log,
    )
    return check_q8(c, bf, q)


def prepare(c, rep, d):
    base = Path(c["base"])
    hf = d / "hf-view"
    materialize(base, hf, rep)
    bf = d / "stock-BF16.gguf"
    a = d / "adapter-BF16.gguf"
    make_adapter(Path(c["adapter"]), a, rep)
    run(
        [
            sys.executable,
            Path(c["llama_cpp"]) / "convert_hf_to_gguf.py",
            hf,
            "--model-name",
            c["name"],
            "--outtype",
            "bf16",
            "--outfile",
            bf,
        ],
        d / "convert.log",
    )
    print("Checking head and all targeted projection layouts…", flush=True)
    check_source(c, rep, bf, a)
    info = quantize(c, bf, d / "stock-Q8_0.gguf", d / "quantize.log")
    need(
        sha(Path(c["adapter"]) / "adapter_model.safetensors") == rep["adapter_sha256"],
        "Adapter changed during conversion",
    )
    return info


def merge(c, rep, stock, d, scale):
    base = stock / "stock-BF16.gguf"
    bf = d / "merged-BF16.gguf"
    _, b = table(base)
    ar, a = table(stock / "adapter-BF16.gguf")
    # Same external multiplier as in llama.cpp. PEFT native scaling applied ONCE.
    effective = scale * float(ar.fields["adapter.lora.alpha"].contents()) / rep["rank"]
    print(
        "Copy original BF16, FP32 merge, external scale",
        scale,
        "effective",
        effective,
        flush=True,
    )
    shutil.copyfile(base, bf)
    with bf.open("r+b") as f:
        for i, k in enumerate(sorted(rep["pairs"])):
            t = b[k]
            A = fp(a[k + ".lora_a"])
            B = fp(a[k + ".lora_b"])
            f.seek(int(t.data_offset))
            for row in range(0, B.shape[0], 256):
                sl = slice(row, row + 256)
                w = fp(t, sl)
                w.add_((B[sl] @ A).mul_(effective))
                y = w.bfloat16()
                need(torch.isfinite(y).all().item(), "Nonfinite " + k)
                bits(y).tofile(f)
            need(f.tell() == int(t.data_offset + t.n_bytes), "Size mismatch " + k)
            if i % 25 == 0:
                print("Merged", i + 1, "/", len(rep["pairs"]), flush=True)
        f.flush()
        os.fsync(f.fileno())
    return bf


def verify_merge(c, rep, stock, bf, scale):
    _, b = table(stock / "stock-BF16.gguf")
    _, m = table(bf)
    need(set(b) == set(m), "Merged tensor list changed")
    logits_head(m[HEAD], reference(c))
    changed = []
    zero = []
    disagree = 0
    tested = 0
    error = {x: 0.0 for x in (0.0, scale, scale * scale, 1.0)}
    # Independent reference: use the original PEFT (not the GGUF adapter).
    with safe_open(
        str(Path(c["adapter"]) / "adapter_model.safetensors"), framework="pt"
    ) as f:
        for k, t in b.items():
            need(
                t.tensor_type == m[k].tensor_type
                and tuple(t.shape) == tuple(m[k].shape),
                "Shape/dtype " + k,
            )
            different = not same(t.data, m[k].data)
            if k not in rep["pairs"]:
                need(not different, "Unexpected modified tensor " + k)
                continue
            (changed if different else zero).append(k)
            p = rep["pairs"][k]
            rows = np.linspace(0, int(t.shape[1]) - 1, 16, dtype=int)
            A = f.get_tensor(p["A"]).bfloat16().float()
            B = f.get_tensor(p["B"])[rows].bfloat16().float()
            delta = (B @ A) * (rep["alpha"] / A.shape[0])
            initial = fp(t, rows)
            actual = fp(m[k], rows)
            for factor in error:
                expected = (initial + delta * factor).bfloat16().float()
                error[factor] += float((expected - actual).square().sum())
                if factor == scale:
                    disagree += int((expected != actual).sum())
                    tested += actual.numel()
    need(
        all(math.isfinite(x) for x in error.values())
        and disagree / max(1, tested) < 0.001,
        "PEFT merge mismatch",
    )
    need(
        error[scale] <= min(error.values())
        and (scale == 0 or (changed and error[scale] < error[0.0])),
        "Unexpected or unmeasurable scale",
    )
    need(scale != 0 or not changed, "Scale zero changed model")
    return dict(
        changed=len(changed),
        unchanged_targets=zero,
        sampled_errors=error,
        sampled_elements=tested,
        rounding_differences=disagree,
    )
