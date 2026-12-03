"""Run the notebook's Python functions in isolated model processes, or replay a matching trial."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter


def validate_weights(base, adapter):
    from opt_yoda import HASHES
    for filename, expected in HASHES.items():
        directory = base if filename in {"pytorch_model.bin", "config.json"} else adapter
        with (Path(directory) / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Файл отличается от зафиксированной ревизии: {filename}")


def measure_forward(model, sample, device):
    import torch
    from opt_yoda import sync
    if device == "mps":
        allocated = torch.mps.current_allocated_memory
    elif device == "cuda":
        allocated = torch.cuda.memory_allocated
    else:
        allocated = lambda: None
    inputs = {k: torch.tensor([sample[k]], device=device) for k in ("input_ids", "attention_mask")}
    with torch.inference_mode():
        model(**inputs, use_cache=False)
        sync(device)
        before = allocated()
        start = perf_counter()
        output = model(**inputs, use_cache=False)
        sync(device)
        elapsed = perf_counter() - start
        after = allocated()
        del output
    return dict(fixed_shape=list(inputs["input_ids"].shape), fixed_forward_s=elapsed,
                allocator_device=device, allocated_before_bytes=before, allocated_with_logits_bytes=after)


def replay(folder, config):
    path = folder / "recorded.json"
    if not path.is_file():
        return {}, "Данные OPT недоступны. Малые опыты доступны."
    record = json.loads(path.read_text())
    for k in ("model", "adapter", "base_revision", "adapter_revision", "tokenizer_revision",
              "dtype", "max_new_tokens", "seed"):
        if record[k] != config[k]:
            return {}, f"Запись не соответствует параметру {k}. Нужен свежий прогон."
    q = record["runs"]["Q"]["quantization"]
    compatible = (q["bnb_4bit_quant_type"] == config["quant_type"]
                  and q["bnb_4bit_compute_dtype"] == config["dtype"]
                  and q["bnb_4bit_use_double_quant"] == config["double_quant"]
                  and q["load_in_4bit"] and config["load_in_4bit"]
                  and config["do_sample"] is False and config["num_beams"] == 1
                  and config["use_cache"] is True and config["attention"] == "eager"
                  and record["adapter_config"] == config["adapter_config"]
                  and [[s["source"], s["target"]] for s in record["samples"]] == config["pairs"]
                  and [record["source_example"][k] for k in ("source","target")] == config["example"])
    if not compatible:
        return {}, "Для выбранной конфигурации подходящей записи нет."
    date = record["runs"]["F"]["utc"][:10]
    return record, f"Сохранённый прогон · {record['device'].upper()} · {date} · показ записи"


def run_experiment(folder, config, functions, mode, device):
    cache = Path.home() / ".cache/ai-masters/seminar13"
    python = Path(os.environ.get("S13_PYTHON", cache / "live/bin/python"))
    if not python.is_file() and "S13_PYTHON" not in os.environ:
        python = Path(sys.executable)
    base = Path(os.environ.get("S13_BASE", cache / "base"))
    adapter = Path(os.environ.get("S13_ADAPTER", cache / "adapter"))
    if mode == "recorded":
        print("Выбран показ сохранённого опыта.")
        return replay(folder, config)
    if device == "cpu" and mode == "auto":
        return replay(folder, config)
    if not all(p.is_dir() for p in (base, adapter)):
        print("Для живого опыта нужны подготовленные веса (prepare_model.py). Открываем сохранённый прогон.")
        return replay(folder, config)
    # Execute the functions defined in the current kernel, including any instructor edits.
    program = "\n\n".join(inspect.getsource(fn) for fn in functions)
    program += """
import json, sys
from pathlib import Path
cfg, base, adapter, mode = json.loads(Path(sys.argv[1]).read_text())
raw = run_opt(mode, cfg, base, adapter)
Path(sys.argv[2]).write_text(json.dumps(raw))
"""
    start = perf_counter()
    runs = {}
    try:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, request, result = (root / f for f in ("experiment.py", "request.json", "result.json"))
            source.write_text(program)
            env = {**os.environ, "PYTHONPATH": str(folder), "HF_HUB_OFFLINE": "1",
                   "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            for variant in ("F", "Q"):
                request.write_text(json.dumps([{**config, "device": device}, str(base), str(adapter), variant]))
                subprocess.run([str(python), str(source), str(request), str(result)], env=env,
                               check=True, capture_output=True, timeout=600 if device == "cpu" else 120)
                runs[variant] = json.loads(result.read_text())
                result.unlink()
    except (OSError, subprocess.SubprocessError) as error:
        print("Живой запуск прерван:", type(error).__name__)
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stderr.decode(errors="replace").strip().splitlines()[-1:])
        return replay(folder, config)
    for k in ("samples","source_example","eos"):
        if runs["F"][k] != runs["Q"][k]:
            raise ValueError(f"Расходятся данные F и Q: {k}")
    return {**config, "runs": runs, **{k:runs["F"][k] for k in ("samples","source_example","eos")}}, (
        f"Живой прогон · {device.upper()} · {runs['F']['utc']} · {perf_counter()-start:.1f} с")
