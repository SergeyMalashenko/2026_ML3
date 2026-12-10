"""Загрузка MambaVision-B-21K и наблюдение за первым scan каждого позднего этапа.

Исходный код NVIDIA и веса загружаются из указанной ревизии Hugging Face.
Модуль не устанавливает пакеты и не загружает модель при импорте.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import types
import warnings

import numpy as np
import torch
import torch.nn.functional as F

MODEL_NAME = "nvidia/MambaVision-B-21K"
REVISION = "bfe552a588f9f250ea0583951ea4dd5a10a198f8"
IMAGE_URL = "https://cdn-uploads.huggingface.co/production/uploads/64414b62603214724ebd2636/4duSnqLf4lrNiAHczSmAN.jpeg"
MATERIALS = Path(__file__).resolve().parent / "materials"
_FILES = {
    "configuration_mambavision.py": "82cd1b02f10cf31f461dd163d831335c9233bc3b50b5f3c13d21032518d01c91",
    "modeling_mambavision.py": "b3fada8d1230b7f854a83b2a715b3bbaf56778a8a3c0c0ad21614a6f5e2096e9",
    "config.json": "f2aec97660a05d3f7a1310192ce193534a9f688b284cd474896c9542cf896d7d",
    "model.safetensors": "2058dddb4971f0f5ee6a444955ac7ee66a3fe677fd08edf134f65afaea330cd7",
}


def choose_device(requested="auto"):
    has_mps = torch.backends.mps.is_built() and torch.backends.mps.is_available()
    if requested == "auto":
        requested = "mps" if has_mps else ("cuda" if torch.cuda.is_available() else "cpu")
    if requested not in {"mps", "cuda", "cpu"}:
        raise ValueError("Выберите auto, cpu, mps или cuda.")
    if requested == "mps":
        if not has_mps:
            raise RuntimeError("MPS недоступен. Выберите cpu.")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Для проверки MPS перезапустите ядро без CPU fallback либо выберите cpu.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Выберите cpu.")
    return torch.device(requested)


def _snapshot(model_name, revision):
    if model_name != MODEL_NAME or revision != REVISION:
        raise ValueError("Адаптер проверен только для закреплённой версии B-21K.")
    directory = os.environ.get("MAMBAVISION_LOCAL")
    if directory:
        base = Path(directory).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        base = Path(snapshot_download(
            repo_id=model_name, revision=revision, allow_patterns=list(_FILES),
        ))
    for name, expected in _FILES.items():
        with (base / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Файл {name} не совпадает с закреплённой ревизией.")
    return base


def selective_scan_torch(u, delta, A, B, C, D=None, z=None,
                         delta_bias=None, delta_softplus=False,
                         return_last_state=False):
    """Рекуррентный scan для вещественных входозависимых B/C в MambaVision.

    Все операции выполняются на устройстве входа, в float32.
    Формула соответствует selective_scan_ref из mamba-ssm 2.2.4:
    https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/selective_scan_interface.py
    """
    if A.is_complex() or B.ndim != 3 or C.ndim != 3:
        raise ValueError("Этот вариант scan предназначен для B/C формы [batch, state, length].")
    tensors = [delta, A, B, C] + [v for v in (D, z, delta_bias) if v is not None]
    if any(v.device != u.device for v in tensors):
        raise ValueError("Все входы scan должны находиться на одном устройстве.")
    dtype = u.dtype
    u, delta, A, B, C = [v.float() for v in (u, delta, A, B, C)]
    if delta_bias is not None:
        delta = delta + delta_bias.float()[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    transition = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    forcing = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    state = u.new_zeros(u.shape[0], u.shape[1], A.shape[1])
    outputs = []
    for t in range(u.shape[-1]):
        state = transition[:, :, t] * state + forcing[:, :, t]
        outputs.append(torch.einsum("bdn,bn->bd", state, C[:, :, t]))
    y = torch.stack(outputs, dim=-1)
    if D is not None:
        y = y + u * D.float()[None, :, None]
    if z is not None:
        y = y * F.silu(z.float())
    y = y.to(dtype)
    return (y, state) if return_last_state else y


@contextmanager
def _timm_imports():
    # Old import paths in the pinned revision are still supported by timm 1.0.15.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Importing from timm.models.(layers|registry) is deprecated.*", category=FutureWarning)
        yield


def load_mambavision(model_name=MODEL_NAME, revision=REVISION,
                     target_device=None, *, torch_scan=None):
    """Сохранить архитектуру NVIDIA и выбрать реализацию selective_scan_fn."""
    target_device = choose_device() if target_device is None else torch.device(target_device)
    # Prefer the original backend if installed. An explicit True/False overrides the choice.
    if torch_scan is None:
        package = {"cuda": "mamba_ssm", "cpu": "mamba_cpu"}.get(target_device.type)
        torch_scan = package is None or importlib.util.find_spec(package) is None
    snapshot = _snapshot(model_name, revision)
    if target_device.type == "cuda" and not torch_scan:
        from transformers import AutoModelForImageClassification
        with _timm_imports():
            model = AutoModelForImageClassification.from_pretrained(
                str(snapshot), trust_remote_code=True, local_files_only=True,
            )
        model.scan_backend = "mamba-ssm"
        return model.float().to(target_device).eval()

    package_name = "seminar14_mambavision_" + target_device.type
    package = types.ModuleType(package_name)
    package.__path__ = [str(snapshot)]
    sys.modules[package_name] = package
    config_spec = importlib.util.spec_from_file_location(
        package_name + ".configuration_mambavision", snapshot / "configuration_mambavision.py",
    )
    config_module = importlib.util.module_from_spec(config_spec)
    sys.modules[config_spec.name] = config_module
    config_spec.loader.exec_module(config_module)
    model_path = snapshot / "modeling_mambavision.py"
    source = model_path.read_text(encoding="utf-8")
    scan_import = "from mamba_ssm.ops.selective_scan_interface import selective_scan_fn"
    if source.count(scan_import) != 1:
        raise RuntimeError("Код модели изменился. Проверьте адаптер scan.")
    model_spec = importlib.util.spec_from_file_location(
        package_name + ".modeling_mambavision", model_path,
    )
    model_module = importlib.util.module_from_spec(model_spec)
    if target_device.type == "cpu" and not torch_scan:
        from mamba_cpu import selective_scan_fn
        model_module.selective_scan_fn = selective_scan_fn
        backend = "mamba-cpu"
    else:
        model_module.selective_scan_fn = selective_scan_torch
        backend = "PyTorch"
    sys.modules[model_spec.name] = model_module
    with _timm_imports():
        exec(compile(source.replace(scan_import, ""), str(model_path), "exec"), model_module.__dict__)
        model = model_module.MambaVisionModelForImageClassification.from_pretrained(
            str(snapshot), local_files_only=True,
        )
    model.scan_backend = backend
    return model.float().to(target_device).eval()


def get_bear():
    """Читать исходный JPEG из комплекта или из карточки модели."""
    from io import BytesIO
    from PIL import Image
    path = MATERIALS / "bear.jpeg"
    if path.exists():
        data = path.read_bytes()
    else:
        import requests
        response = requests.get(IMAGE_URL, timeout=60)
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != "92a0ab00f3a0b9f6de5162449a8b79167363897fb489c172eebc244bccef23cb":
        raise ValueError("Изображение отличается от использованного в примере.")
    return Image.open(BytesIO(data)).convert("RGB")


@contextmanager
def observe(model):
    """Read-only hooks for one image at 224². Remove hooks even if inference fails."""
    taps, handles = {}, []
    def keep(key):
        def capture(module, args, output):
            taps[key] = output.detach().cpu().clone()
        return capture

    def before(key):
        def capture(module, args):
            taps[key] = args[0].detach().cpu().clone()
        return capture

    try:
        for i, level in enumerate(model.model.levels, 1):
            handles.append(level.register_forward_pre_hook(before(f"stage{i}")))
            if i > 2:
                mix = level.blocks[0].mixer
                handles.extend([
                    level.blocks[0].register_forward_pre_hook(before(f"tokens{i}")),
                    mix.x_proj.register_forward_pre_hook(before(f"x{i}")),
                    mix.x_proj.register_forward_hook(keep(f"bc{i}")),
                    mix.dt_proj.register_forward_hook(keep(f"dt{i}")),
                    mix.out_proj.register_forward_pre_hook(before(f"cat{i}")),
                ])
        yield taps
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def collect_example(model, inputs, logits, taps):
    """Save a small observation of the model. 'out' is captured before concatenation's out_proj."""
    check = [tuple(taps[f"stage{i}"].shape) for i in range(1,5)]
    if check != [(1,128,56,56),(1,256,28,28),(1,512,14,14),(1,1024,7,7)]:
        raise ValueError("Ожидалась одна картинка с входом 224 × 224.")
    mean = torch.tensor(model.config.mean)[:, None, None]
    std = torch.tensor(model.config.std)[:, None, None]
    crop = inputs[0].detach().cpu() * std + mean
    result = dict(
        image=(crop.permute(1,2,0).clamp(0,1)*255).round().byte().numpy(),
        logits=logits[0].cpu().float().numpy(),
        names=np.array([model.config.id2label[i] for i in range(logits.size(-1))]),
        shapes=np.array(check), params=np.array(sum(p.numel() for p in model.parameters())),
        backend=np.array(f"{inputs.device.type} · {model.scan_backend}"),
        revision=np.array(REVISION),
    )
    for i in (1,2):
        features = taps[f"stage{i}"][0].flatten(1).T
        result[f"energy{i}"] = features.float().square().mean(-1).sqrt().numpy()
    for i in (3,4):
        key = str(i)
        mix = model.model.levels[i-1].blocks[0].mixer
        features = taps["stage"+key][0].flatten(1).T
        torch.testing.assert_close(taps["tokens"+key][0], features, rtol=0, atol=0)
        # dt_proj has already applied its bias. NVIDIA also passes that bias to scan.
        delta = F.softplus(taps["dt"+key] + mix.dt_proj.bias.float().cpu())
        _, b, c = taps["bc"+key].split([mix.dt_rank,mix.d_state,mix.d_state], dim=-1)
        x = taps["x"+key]
        out = taps["cat"+key][0,:,:x.shape[1]]
        for name, value in {
            "x": x, "delta": delta, "b": b, "c": c, "out": out,
            "a": -mix.A_log.float().exp().cpu(), "d": mix.D.float().cpu(),
            "energy": features.float().square().mean(-1).sqrt(),
        }.items():
            result[name+key] = value.detach().contiguous().numpy()
    return result


def channel_trace(example, stage=3, channel=0):
    """Replay one channel of the observed scan, and compare with the backend output."""
    if stage not in (3, 4):
        raise ValueError("Выберите третий или четвёртый этап.")
    key = str(stage)
    x = example["x"+key][:,channel]
    dt = example["delta"+key][:,channel]
    A = example["a"+key][channel]
    decay = np.exp(dt[:,None]*A[None,:])
    write = (dt*x)[:,None]*example["b"+key]
    state = np.empty_like(write)
    h = np.zeros_like(A)
    for k in range(len(x)):
        h = decay[k]*h + write[k]
        state[k] = h
    read = np.sum(example["c"+key]*state, axis=-1)
    skip = example["d"+key][channel]*x
    actual = example["out"+key][:,channel]
    return dict(x=x, delta=dt, state=state, read=read, skip=skip, actual=actual,
                error=float(np.max(np.abs(read+skip-actual))))


def load_example():
    """Reproduce the seminar plots offline, without downloading model weights."""
    with np.load(MATERIALS / "example.npz", allow_pickle=False) as saved:
        return {key:saved[key] for key in saved.files}
