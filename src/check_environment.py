"""Verify core and optional Radeon Cloud dependencies."""

from __future__ import annotations

import argparse
import importlib
import shutil


def _module(name: str, required: bool, missing: list[str]) -> None:
    try:
        module = importlib.import_module(name)
        print(f"{name}: {getattr(module, '__version__', 'installed')}")
    except ImportError:
        status = "MISSING" if required else "not installed (optional)"
        print(f"{name}: {status}")
        if required:
            missing.append(name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-models", action="store_true")
    args = parser.parse_args()
    missing: list[str] = []
    for name in ("cv2", "numpy"):
        _module(name, True, missing)
    for name in ("diffusers", "transformers", "accelerate"):
        _module(name, args.require_models, missing)
    _module("sam2", False, missing)

    try:
        import torch

        print(f"torch: {torch.__version__}")
        print(f"ROCm/HIP: {torch.version.hip}")
        print(f"GPU available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            value = torch.randn((512, 512), device="cuda", dtype=torch.float16)
            print(f"GPU matrix test: {tuple((value @ value).shape)}")
        elif args.require_models:
            missing.append("ROCm GPU")
    except ImportError:
        print("torch: not installed (optional for deterministic core)")
        if args.require_models:
            missing.append("torch")

    print(f"ffmpeg: {shutil.which('ffmpeg') or 'not found (audio remux unavailable)'}")
    if missing:
        print("Missing requirements: " + ", ".join(missing))
        return 1
    print("Environment check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
