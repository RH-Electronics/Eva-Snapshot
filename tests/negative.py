"""Negative cases. Operate only on an isolated temporary copy of fixture files."""

import shutil
import sys
import tempfile
from pathlib import Path

from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import audit, read, write
from runtime import check_flags
from weights import check_q8, table


def rejected(fn):
    try:
        fn()
    except ValueError as e:
        print("Rejected:", e)
        return
    raise AssertionError("invalid input accepted")


c = read(Path(sys.argv[1]))
with tempfile.TemporaryDirectory() as tmp:
    temp = Path(tmp)
    ad = temp / "adapter"
    shutil.copytree(c["adapter"], ad)
    c["adapter"] = str(ad)
    original = load_file(ad / "adapter_model.safetensors")
    key = next(iter(original))
    for mutant in [
        {k: v for k, v in original.items() if k != key},
        original | {"base_model.model.lm_head.lora_A.weight": original[key].clone()},
        original | {key: original[key][:1].clone()},
        original | {"model.embed_tokens.weight": original[key].clone()},
    ]:
        save_file(mutant, ad / "adapter_model.safetensors")
        rejected(lambda: audit(c))
    save_file(original, ad / "adapter_model.safetensors")
    cfg = read(ad / "adapter_config.json")
    for patch in [
        dict(use_rslora=True),
        dict(use_dora=True),
        dict(modules_to_save=["lm_head"]),
        dict(base_model_name_or_path="wrong"),
    ]:
        write(ad / "adapter_config.json", cfg | patch)
        rejected(lambda: audit(c))
    rejected(lambda: check_flags(["--lora", "/tmp/another.gguf"]))
    folder = Path(c["work"]) / c["name"] / "preview"
    q = temp / "wrong.gguf"
    shutil.copyfile(folder / "stock-Q8_0.gguf", q)
    pos = int(table(q)[1]["output.weight"].data_offset)
    with q.open("r+b") as f:
        f.seek(pos)
        old = f.read(1)
        f.seek(pos)
        f.write(bytes([old[0] ^ 1]))
    rejected(lambda: check_q8(c, folder / "stock-BF16.gguf", q))
    print("Negative checks PASS")
