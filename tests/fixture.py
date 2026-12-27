"""Generate a tiny Gemma 4 and PEFT fixture, offline, entirely random weights."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    PreTrainedTokenizerFast,
)

p = argparse.ArgumentParser()
p.add_argument("destination", type=Path)
p.add_argument("llama_cpp", type=Path)
args = p.parse_args()
d = args.destination.resolve()
d.mkdir(parents=True, exist_ok=False)
base = d / "base"
adapter = d / "adapter"
adapter.mkdir()
torch.manual_seed(19)
tokens = [
    "<pad>",
    "<eos>",
    "<bos>",
    "<unk>",
    "<|turn>",
    "<turn|>",
    "<|channel>",
    "<channel|>",
]
tokens += list(
    dict.fromkeys(
        "▁\n"
        + "".join(chr(i) for i in range(32, 127))
        + "".join(chr(i) for i in range(1040, 1104))
        + "ёЁ💋❤️‍🔥’—…"
    )
)
tokens += ["to"]
tokens += [f"tok{i}" for i in range(len(tokens), 256)]
t = Tokenizer(
    models.BPE(
        {v: i for i, v in enumerate(tokens)},
        merges=[("t", "o")],
        byte_fallback=True,
        unk_token="<unk>",
    )
)
t.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
tok = PreTrainedTokenizerFast(
    tokenizer_object=t,
    unk_token="<unk>",
    eos_token="<eos>",
    bos_token="<bos>",
    pad_token="<pad>",
    chat_template=r"""{{bos_token}}{% for m in messages %}{{'<|turn>' ~ ('model' if m.role=='assistant' else m.role) ~ '\n' ~ m.content ~ '<turn|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|turn>model\n<|channel>thought\n<channel|>'}}{% endif %}""",
)
tok.add_special_tokens({"additional_special_tokens": tokens[4:8]})
tok.save_pretrained(base)
tc = Gemma4TextConfig(
    vocab_size=256,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=64,
    global_head_dim=128,
    attention_k_eq_v=True,
    num_global_key_value_heads=1,
    hidden_size_per_layer_input=0,
    layer_types=["sliding_attention", "full_attention"],
    sliding_window=128,
    final_logit_softcapping=30.0,
    use_bidirectional_attention="vision",
    tie_word_embeddings=True,
)
cfg = Gemma4Config(
    text_config=tc, vision_config=None, audio_config=None, tie_word_embeddings=True
)
model = Gemma4ForConditionalGeneration(cfg).eval().bfloat16()
model.save_pretrained(base, max_shard_size="900KB")


def write(f, data):
    f.write_text(json.dumps(data, indent=2) + "\n")


a = {}
for k, x in model.state_dict().items():
    if ".layers." not in k or not k.endswith("_proj.weight"):
        continue
    n = "base_model.model." + k[:-7]
    for l, shape in [("A", (8, x.size(1))), ("B", (x.size(0), 8))]:
        a[n + ".lora_" + l + ".weight"] = (0.04 * torch.randn(*shape)).bfloat16()
save_file(a, adapter / "adapter_model.safetensors")
write(
    adapter / "adapter_config.json",
    dict(
        peft_type="LORA",
        r=8,
        lora_alpha=16,
        bias="none",
        base_model_name_or_path=str(base),
    ),
)
ll = args.llama_cpp.resolve()
write(
    d / "test.json",
    dict(
        name="Eva-Demo",
        base=str(base),
        adapter=str(adapter),
        work=str(d / "out"),
        llama_cpp=str(ll),
        bin=str(ll / "build/bin"),
        expected_pairs=13,
        context=4096,
        server_args=["-ngl", "0", "-t", "2"],
        threads=2,
    ),
)
