"""Prepare the pinned files for the seminar's live experiment. Uses only Python's standard library."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

RELEASE = "https://github.com/SergeyMalashenko/2026_ML3/releases/download/seminar13-opt-v1"
BASE_ZIP_SHA = "f3ec32f9da6119bc4692d77748f2c70de7bce4d6bf4d4fbe22d0079919a68b7f"

BASE_REV = "08ab08cc4b72ff5593870b5d527cf4230323703c"
ADAPTER_REV = "4af07f5985987f04a076b1bfa32e6b7253a445d2"
# Files actually read by the model and tokenizer loaders.
HASHES = {
    "config.json": "3ec75df0e166476e342cf95226ba775d8155449a7b1e430728b3ca26b425e4ab",
    "pytorch_model.bin": "a5223ae6f3c26c6d90003f96a6bcd9a4aaaef0d36fca6469112efeeb985f2842",
    "adapter_model.safetensors": "906f0749183730d1d21788d274270f9e600f22fdec5dcba3352ab5865b9d0143",
    "adapter_config.json": "1ef4f67cfe750c379417ceb4376a133c258385b6f4181754cff51ec4b6ae1e39",
    "tokenizer.json": "1b1cb0813f809ba63e234e0a4012a17e87ae8811668033299fec05aaae05ed38",
    "tokenizer_config.json": "0d071d1de74935e74d7f80ded04fcea89d890989ef3c59ce6e5148b5a4f69393",
    "special_tokens_map.json": "6116a89c2837a07381c42cff056291d74fc83aa0b1d19e1a96fbf30def8a5fc5",
    "added_tokens.json": "61e8650c69f7b2fce7cebc87f721b589937436a795f4dcc96bffe0b4ca3d2b4f",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
}

def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def verified(path, expected):
    return path.is_file() and digest(path) == expected


def download(url, path):
    with urlopen(url, timeout=90) as response, path.open("wb") as target:
        shutil.copyfileobj(response, target, 1024 * 1024)


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    base, adapter = cache / "base", cache / "adapter"
    for folder in (base, adapter):
        folder.mkdir(exist_ok=True)
    base_files = ("config.json", "pytorch_model.bin")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        tmp = Path(tmp)
        if not all(verified(base / name, HASHES[name]) for name in base_files):
            archive = tmp / "opt-350m-base.zip"
            print("Загрузка OPT-350M из GitHub Release (663 МБ)…", flush=True)
            download(f"{RELEASE}/{archive.name}", archive)
            if not verified(archive, BASE_ZIP_SHA):
                raise ValueError("Неверная контрольная сумма архива OPT-350M")
            with ZipFile(archive) as bundle:
                for name in (*base_files, "LICENSE.md", "NOTICE.txt"):
                    with bundle.open(name) as src, (tmp / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
            for name in base_files:
                if not verified(tmp / name, HASHES[name]):
                    raise ValueError(f"Файл OPT-350M отличается от указанной ревизии: {name}")
            for name in (*base_files, "LICENSE.md", "NOTICE.txt"):
                os.replace(tmp / name, base / name)
        for name, expected in HASHES.items():
            if name in base_files or verified(adapter / name, expected):
                continue
            print(f"Загрузка из репозитория автора адаптера: {name}", flush=True)
            url = f"https://huggingface.co/dvgodoy/opt-350m-lora-yoda/resolve/{ADAPTER_REV}/{name}"
            download(url, tmp / name)
            if not verified(tmp / name, expected):
                raise ValueError(f"Файл адаптера отличается от указанной ревизии: {name}")
            os.replace(tmp / name, adapter / name)
    return base, adapter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/ai-masters/seminar13")
    base, adapter = prepare(parser.parse_args().cache)
    print(f"OPT-350M: {base}\nАдаптер и токенизатор: {adapter}")
