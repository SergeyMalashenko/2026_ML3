"""Offline inference worker for seminar 13. One process per base loading mode."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prepare_model import ADAPTER_REV, BASE_REV, HASHES

# Fixed before the first run. Three short, original statements with checkable
# facts (quantity, colour, place). No verified separation from training data.
CONTROLS = [
    ("Two keys are on the table.", "On the table, two keys are."),
    ("The red boat crossed the lake.", "Across the lake, the red boat went."),
    ("Mira left the lamp by the gate.", "By the gate, the lamp Mira left."),
]
SOURCE_PAIR = ("The birch canoe slid on the smooth planks.",
               "On the smooth planks, the birch canoe slid.")
MAX_NEW = 20
SEED = 13


def encode_pair(tokenizer, source, target):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": source}], tokenize=False, add_generation_prompt=True
    )
    full = prompt + target
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded.offset_mapping
    assert all(not (a < len(prompt) < b) for a, b in offsets)
    ids = list(encoded.input_ids)
    first = next(i for i, (a, b) in enumerate(offsets) if a >= len(prompt) and b > a)
    prefix_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    assert ids[:first] == prefix_ids and first > 0
    labels = [-100] * first + ids[first:]
    assert tokenizer.decode(ids[first:], clean_up_tokenization_spaces=False) == target
    # Two right-pad positions make the loss mask visible; no EOS in the target.
    return dict(source=source, target=target, prompt=prompt, first=first,
                input_ids=ids + [tokenizer.pad_token_id] * 2,
                attention_mask=[1] * len(ids) + [0, 0], labels=labels + [-100, -100],
                tokens=tokenizer.convert_ids_to_tokens(ids + [tokenizer.pad_token_id] * 2),
                pieces=[tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in ids],
                scored_tokens=sum(y != -100 for y in labels[1:]))


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def evaluate(model, tokenizer, samples, device):
    def batch(sample):
        return {key: torch.tensor([sample[key]], device=device) for key in ("input_ids", "attention_mask")}

    fixed = batch(samples[0])
    model(**fixed, use_cache=False)
    sync(device)
    before = torch.mps.current_allocated_memory() if device == "mps" else None
    start = perf_counter()
    fixed_output = model(**fixed, use_cache=False)
    sync(device)
    forward_s = perf_counter() - start
    after = torch.mps.current_allocated_memory() if device == "mps" else None
    del fixed_output

    rows = []
    for sample in samples:
        inputs = batch(sample)
        start = perf_counter()
        logits = model(**inputs, use_cache=False).logits[:, :-1].float()
        shifted = torch.tensor([sample["labels"][1:]], device=device)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shifted.flatten(),
                              ignore_index=-100, reduction="sum").item()
        sync(device)
        score_s = perf_counter() - start
        assert torch.isfinite(torch.tensor(nll))
        prompt_ids = inputs["input_ids"][:, :sample["first"]]
        start = perf_counter()
        generated = model.generate(
            input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids),
            do_sample=False, num_beams=1, use_cache=True, max_new_tokens=MAX_NEW,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )[0, prompt_ids.shape[1]:].tolist()
        sync(device)
        rows.append(dict(nll_sum=nll, count=sample["scored_tokens"], score_s=score_s,
                         generation_s=perf_counter()-start, generated_ids=generated,
                         generated=tokenizer.decode(generated, skip_special_tokens=True)))
    return dict(rows=rows, mean_token_nll=sum(row["nll_sum"] for row in rows)/sum(row["count"] for row in rows),
                fixed_shape=list(fixed["input_ids"].shape), warm_forwards=1, fixed_forward_s=forward_s,
                mps_current_before_bytes=before, mps_current_with_logits_bytes=after)


def load_base(base, mode, device):
    dtype = torch.float16
    config = None
    if mode == "Q":
        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=False)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, weights_only=True, use_safetensors=False, dtype=dtype, device_map={"": device},
        attn_implementation="eager", quantization_config=config,
    ).eval()
    return model, config


def projection_info(model):
    layer = model.model.decoder.layers[0].self_attn.q_proj
    state = getattr(layer.weight, "quant_state", None)
    norm = model.model.decoder.layers[0].self_attn_layer_norm
    info = dict(layer_class=type(layer).__name__, logical_shape=[layer.out_features, layer.in_features],
                packed_shape=list(layer.weight.shape), weight_dtype=str(layer.weight.dtype),
                weight_device=str(layer.weight.device), blocksize=None, norm_class=type(norm).__name__,
                norm_dtype=str(norm.weight.dtype), compute_dtype=str(layer.weight.dtype))
    if state is not None:
        info.update(quant_type=state.quant_type, blocksize=state.blocksize,
                    scales=state.absmax.flatten()[:4].tolist(), scale_dtype=str(state.absmax.dtype),
                    compute_dtype=str(layer.compute_dtype), codebook=state.code.tolist())
    return info


def attach_yoda(model, adapter):
    from peft import PeftModel
    return PeftModel.from_pretrained(
        model, adapter, adapter_name="yoda", is_trainable=False,
        autocast_adapter_dtype=False, local_files_only=True,
    ).eval()


def adapter_info(model):
    layer = model.get_base_model().model.decoder.layers[0].self_attn.q_proj
    config = model.peft_config["yoda"]
    return dict(wrapped_projection=str(layer), active=list(model.active_adapters),
                config=dict(r=config.r, lora_alpha=config.lora_alpha, target_modules=sorted(config.target_modules),
                            bias=config.bias, lora_dropout=config.lora_dropout),
                a_shape=list(layer.lora_A["yoda"].weight.shape),
                b_shape=list(layer.lora_B["yoda"].weight.shape), scale=layer.scaling["yoda"])


def compare_adapter(model, tokenizer, samples, device):
    with model.disable_adapter():
        off = evaluate(model, tokenizer, samples, device)
    on = evaluate(model, tokenizer, samples, device)
    return {"Q": off, "Q+L": on}


def run(mode, device):
    if device == "mps" and not (torch.backends.mps.is_built() and torch.backends.mps.is_available()):
        raise RuntimeError("MPS недоступен")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна")
    if device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Для измерения MPS отключите автоматический CPU fallback.")
    base, adapter = (Path(os.environ[name]) for name in ("S13_BASE", "S13_ADAPTER"))
    for name, expected in HASHES.items():
        path = (base if name in {"pytorch_model.bin", "config.json"} else adapter) / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Файл отличается от зафиксированной ревизии: {name}")
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True, use_fast=True)
    samples = [encode_pair(tokenizer, *pair) for pair in CONTROLS]
    source_example = encode_pair(tokenizer, *SOURCE_PAIR)
    start = perf_counter()
    model, config = load_base(base, mode, device)
    sync(device)
    load_s = perf_counter() - start
    assert max(tokenizer.get_vocab().values()) < model.get_input_embeddings().num_embeddings
    projection = projection_info(model)
    if mode == "Q":
        assert projection["quant_type"] == "nf4"
    report = dict(utc=datetime.now(timezone.utc).isoformat(), device=device, os=platform.platform(),
                  python=platform.python_version(), versions={p:version(p) for p in
                    ("torch","transformers","peft","bitsandbytes","accelerate","kernels","tokenizers","safetensors")},
                  model="facebook/opt-350m", base_revision=BASE_REV, adapter="dvgodoy/opt-350m-lora-yoda",
                  tokenizer_revision=ADAPTER_REV, adapter_revision=ADAPTER_REV, sha256=HASHES,
                  samples=samples, source_example=source_example, seed=SEED, max_new_tokens=MAX_NEW,
                  eos=tokenizer.eos_token_id, pad=tokenizer.pad_token_id, decoding="greedy; beams=1; KV cache on",
                  scoring="response text only; no EOS; shifted sum NLL / scored tokens; no KV cache",
                  measurement="batch 1; eager; eval, inference_mode; fixed forward retains logits; synchronized; no peak",
                  dtype="float16", quantization=config.to_dict() if config else None,
                  load_s=load_s, base_footprint_bytes=model.get_memory_footprint(),
                  **projection, results={})
    if mode == "Q":
        start = perf_counter()
        model = attach_yoda(model, adapter)
        report.update(adapter_info(model))
        sync(device)
        report["adapter_load_s"] = perf_counter()-start
        pairs = [(n,p) for n,p in model.named_parameters() if "lora_" in n]
        report.update(adapter_entries=sum(p.numel() for n,p in pairs), adapter_dtypes=sorted({str(p.dtype) for n,p in pairs}),
                      active_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      adapter_shapes={n:list(p.shape) for n,p in pairs if "layers.0." in n},
                      resident_footprint_bytes=model.get_memory_footprint())
        assert len(pairs) == 24*2*2 and not report["active_trainable"]
        report["results"] = compare_adapter(model, tokenizer, samples, device)
    else:
        report["results"]["F"] = evaluate(model, tokenizer, samples, device)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["F", "Q"])
    parser.add_argument("--device", required=True, choices=["cpu", "mps", "cuda"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.mode, args.device), ensure_ascii=False, indent=2))
