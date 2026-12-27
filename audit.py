"""Gemma 4 dense HF + ordinary PEFT -> checked, unscaled text LoRA."""

import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path

import gguf
import torch
from safetensors import safe_open
from safetensors.torch import save_file

EMB = "model.language_model.embed_tokens.weight"
HEAD = "lm_head.weight"
INDEX = "model.safetensors.index.json"
PREFIX = "model.language_model.layers."
PROJ = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, obj):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def uid(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def tensor(p, k):
    with safe_open(str(p), framework="pt", device="cpu") as f:
        return f.get_tensor(k)


def index(base):
    if (base / INDEX).is_file():
        idx = read(base / INDEX)["weight_map"]
    else:
        with safe_open(str(base / "model.safetensors"), framework="pt") as f:
            idx = {k: "model.safetensors" for k in f.keys()}
    need(
        EMB in idx and HEAD not in idx,
        "Expected tied stock Gemma 4 HF, without separate lm_head",
    )
    for n in set(idx.values()):
        need(n == Path(n).name and n.endswith(".safetensors"), f"Bad shard name {n}")
        with safe_open(str(base / n), framework="pt") as f:
            for name in f.keys():
                if name.startswith(PREFIX) and name.endswith("_proj.weight"):
                    need(
                        f.get_slice(name).get_dtype() == "BF16", "Non-BF16 base " + name
                    )
            need(
                set(f.keys()) == {k for k, v in idx.items() if v == n},
                f"Index mismatch {n}",
            )
    return idx


def base_files(base, idx):
    return sorted(
        set(idx.values())
        | {
            p.name
            for p in base.iterdir()
            if p.is_file()
            and p.suffix in {".json", ".jinja", ".model", ".txt", ".tiktoken"}
        }
    )


def normalize(k):
    k = k.removeprefix("base_model.model.")
    if k.startswith("model.model.language_model."):
        k = k.removeprefix("model.")
    if k.startswith("language_model."):
        k = "model." + k
    if k.startswith("model.layers."):
        k = "model.language_model." + k[len("model.") :]
    return k


def audit(c):
    base, ad = Path(c["base"]), Path(c["adapter"])
    config = read(base / "config.json")
    tc = config["text_config"]
    need(
        config["model_type"] == "gemma4"
        and not tc.get("enable_moe_block")
        and not tc.get("num_experts"),
        "Expected dense Gemma 4",
    )
    need(
        config.get("tie_word_embeddings", True)
        and tc.get("tie_word_embeddings", True)
        and not config.get("quantization_config"),
        "Expected stock BF16, tied embeddings",
    )
    need((base / "tokenizer.json").is_file(), "Missing tokenizer.json")
    idx = index(base)
    w = tensor(base / idx[EMB], EMB)
    need(
        w.dtype == torch.bfloat16
        and list(w.shape) == [tc["vocab_size"], tc["hidden_size"]],
        "Embedding shape/dtype",
    )
    ap = ad / "adapter_model.safetensors"
    ac = read(ad / "adapter_config.json")
    need(
        ac.get("peft_type") == "LORA" and ac.get("bias", "none") == "none",
        "Only ordinary PEFT LoRA, bias=none",
    )
    for key in (
        "modules_to_save",
        "use_dora",
        "use_rslora",
        "fan_in_fan_out",
        "rank_pattern",
        "alpha_pattern",
        "lora_bias",
        "alora_invocation_tokens",
        "trainable_token_indices",
        "layer_replication",
        "target_parameters",
        "use_qalora",
        "megatron_config",
        "arrow_config",
        "ensure_weight_tying",
    ):
        need(not ac.get(key), f"Unsupported PEFT option {key}")
    init = ac.get("init_lora_weights", True)
    need(
        init in (True, False, "gaussian"),
        "Nonstandard initialization may require a converted adapter",
    )
    r = ac["r"]
    alpha = ac["lora_alpha"]
    need(
        type(r) == int
        and r > 0
        and type(alpha) in (int, float)
        and math.isfinite(alpha)
        and alpha > 0,
        "Invalid r/alpha",
    )
    declared = ac.get("base_model_name_or_path") or ""
    matches = declared in [str(base), base.name, *c.get("base_aliases", [])] or (
        declared
        and Path(declared).expanduser().is_absolute()
        and Path(declared).expanduser().resolve() == base
    )
    need(
        matches or (not declared and c.get("base_sha256")),
        f"PEFT base {declared!r} differs. Verify lineage before listing an alias.",
    )
    pairs = {}
    excluded = {}
    seen = set()
    with safe_open(str(ap), framework="pt") as f:
        for raw in f.keys():
            m = re.fullmatch(r"(.+)\.lora_([AB])(?:\.default)?\.weight", normalize(raw))
            need(m, f"Full weights, embeddings or unsupported key {raw}")
            name, side = m.groups()
            need((name, side) not in seen, "Duplicate key " + raw)
            seen.add((name, side))
            if re.match(
                r"^(?:model\.)?(?:vision_tower|vision_model|multi_modal_projector|mm_projector|embed_vision|audio_tower|embed_audio)\.",
                name,
            ):
                need(
                    c.get("exclude_nontext") is True,
                    "Non-text pairs present. Review and opt into explicit text-only extraction.",
                )
                excluded.setdefault(name, {})[side] = raw
                continue
            need(name.startswith(PREFIX), "Unsupported layer (head/embedding?) " + raw)
            layer, sub = name[len(PREFIX) :].split(".", 1)
            need(
                layer.isdigit() and sub in PROJ and name + ".weight" in idx,
                "Unknown projection " + raw,
            )
            key = f"blk.{int(layer)}.{PROJ[sub]}.weight"
            entry = pairs.setdefault(key, {"hf": name + ".weight"})
            need(
                side not in entry and entry["hf"] == name + ".weight",
                "Ambiguous key " + raw,
            )
            entry[side] = raw
        need(
            pairs and all(set(p) == {"A", "B"} for p in excluded.values()),
            "Missing text pairs or incomplete excluded pair",
        )
        need(
            c.get("expected_pairs") in (None, len(pairs)),
            f"Unexpected pair count {len(pairs)}",
        )
        for k, p in pairs.items():
            need(set(p) == {"hf", "A", "B"}, "Incomplete pair " + k)
            t = tensor(base / idx[p["hf"]], p["hf"])
            need(
                t.ndim == 2 and t.dtype == torch.bfloat16,
                "Base target must be BF16 " + k,
            )
            for side, shape in [("A", (r, t.shape[1])), ("B", (t.shape[0], r))]:
                v = f.get_tensor(p[side])
                need(
                    v.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and tuple(v.shape) == shape
                    and torch.isfinite(v.bfloat16()).all().item(),
                    f"Bad shape/dtype/nonfinite {p[side]}",
                )
                p[side + "_dtype"] = str(v.dtype)
    print("SHA-256: original HF shards, config, tokenizer and PEFT…", flush=True)
    files = {n: sha(base / n) for n in base_files(base, idx)}
    digest = uid(files)
    need(
        not c.get("base_sha256") or c["base_sha256"] == digest,
        "Base fingerprint mismatch",
    )
    return dict(
        base_sha256=digest,
        base_files=files,
        base_declared=declared,
        base_pinned=bool(c.get("base_sha256")),
        adapter_sha256=sha(ap),
        config_sha256=sha(ad / "adapter_config.json"),
        rank=r,
        alpha=alpha,
        scaling=alpha / r,
        count=len(pairs),
        pairs=pairs,
        excluded=excluded,
        shape=list(w.shape),
        layers=tc["num_hidden_layers"],
    )


def materialize(base, d, report):
    # Link original read-only shards into a fresh conversion view. Only new files are written.
    d.mkdir()
    idx = index(base)
    for n in report["base_files"]:
        if n in (INDEX, "config.json", "generation_config.json") or n.endswith(
            ".safetensors"
        ):
            continue
        shutil.copyfile(base / n, d / n)
    cfg = read(base / "config.json")
    cfg["tie_word_embeddings"] = cfg["text_config"]["tie_word_embeddings"] = False
    write(d / "config.json", cfg)
    if (base / "generation_config.json").exists():
        gen = read(base / "generation_config.json")
        gen["tie_word_embeddings"] = False
        write(d / "generation_config.json", gen)
    for n in sorted(set(idx.values())):
        (d / ("model-base.safetensors" if n == "model.safetensors" else n)).symlink_to(
            base / n
        )
    data = {
        k: "model-base.safetensors" if n == "model.safetensors" else n
        for k, n in idx.items()
    }
    head = "model-original-output.safetensors"
    need(not os.path.lexists(d / head), "Reserved filename")
    save_file(
        {HEAD: tensor(base / idx[EMB], EMB).contiguous()},
        str(d / head),
        metadata={"format": "pt"},
    )
    data[HEAD] = head
    write(d / INDEX, {"metadata": {}, "weight_map": data})


def make_adapter(ad, path, report):
    # Dense Gemma4 q/k/v/o and FFN weights are stored without reordering.
    # Preparation checks every matching HF -> GGUF matrix byte for byte.
    wr = gguf.GGUFWriter(path, "gemma4", use_temp_file=True)
    wr.add_type("adapter")
    wr.add_string("adapter.type", "lora")
    wr.add_float32("adapter.lora.alpha", float(report["alpha"]))
    with safe_open(str(ad / "adapter_model.safetensors"), framework="pt") as f:
        for k, p in sorted(report["pairs"].items()):
            for letter in "AB":
                x = (
                    f.get_tensor(p[letter])
                    .bfloat16()
                    .contiguous()
                    .view(torch.uint8)
                    .numpy()
                )
                wr.add_tensor(
                    k + ".lora_" + letter.lower(),
                    x,
                    raw_dtype=gguf.GGMLQuantizationType.BF16,
                )
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
