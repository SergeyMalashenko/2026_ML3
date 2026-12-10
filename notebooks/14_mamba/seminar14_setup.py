"""Подготовка зависимостей семинара без замены установленного PyTorch."""
import importlib.metadata
import importlib.util
import subprocess
import sys


def prepare_environment():
    packages = {
        "numpy": "numpy>=1.26,<3", "scipy": "scipy>=1.11,<2",
        "matplotlib": "matplotlib>=3.7,<4", "PIL": "pillow>=10",
        "torch": "torch>=2.6", "torchvision": "torchvision>=0.21",
        "nengo": "nengo==4.1.0", "timm": "timm==1.0.15",
        "transformers": "transformers==4.57.6", "einops": "einops==0.8.1",
        "requests": "requests>=2.31", "matplotlib_inline": "matplotlib-inline",
    }
    missing = [requirement for module, requirement in packages.items()
               if importlib.util.find_spec(module) is None]
    if importlib.util.find_spec("transformers") is not None:
        major = int(importlib.metadata.version("transformers").split(".")[0])
        if major != 4:
            if "transformers" in sys.modules:
                raise RuntimeError("Перезапустите ядро: модель NVIDIA использует Transformers 4.")
            missing.append(packages["transformers"])
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *missing])
