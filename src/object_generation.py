"""Generate isolated object-reference candidates locally with SDXL-Turbo on ROCm."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GenerationConfig:
    prompt: str
    output_dir: Path
    model_id: str = "stabilityai/sdxl-turbo"
    seed: int = 1425
    candidate_count: int = 1
    width: int = 512
    height: int = 512
    inference_steps: int = 1
    guidance_scale: float = 0.0
    device: str = "cuda"


@dataclass(frozen=True)
class GenerationResult:
    candidate_paths: tuple[Path, ...]
    metadata_path: Path


def build_isolated_object_prompt(user_prompt: str) -> str:
    return (
        f"{user_prompt}. A single complete object, viewed from an elevated three-quarter "
        "top-down angle, centered with generous padding, realistic clean details. "
        "Perfectly flat solid bright green chroma-key background, one uniform color, "
        "no floor, no scenery, no cast shadow, no reflection, no text, no watermark. "
        "Do not use green on the object."
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def generate_object_candidates(config: GenerationConfig) -> GenerationResult:
    if not config.prompt.strip():
        raise ValueError("Object prompt cannot be empty")
    if config.candidate_count <= 0:
        raise ValueError("candidate_count must be positive")
    if config.width % 8 or config.height % 8:
        raise ValueError("Generation width and height must be divisible by 8")

    try:
        import torch
        from diffusers import AutoPipelineForText2Image
    except ImportError as exc:
        raise RuntimeError(
            "Object generation requires torch and diffusers in the active ROCm environment. "
            "Activate /workspace/rocm-venv first."
        ) from exc

    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU is not available to PyTorch (torch.cuda.is_available() is False)")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if config.device == "cuda" else torch.float32
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if config.device == "cuda":
        load_kwargs["variant"] = "fp16"

    pipeline = AutoPipelineForText2Image.from_pretrained(config.model_id, **load_kwargs)
    pipeline = pipeline.to(config.device)
    pipeline.enable_attention_slicing()
    if hasattr(pipeline, "vae"):
        pipeline.vae.enable_slicing()

    full_prompt = build_isolated_object_prompt(config.prompt)
    negative = (
        "multiple objects, cropped object, green object, grass, road, room, background texture, "
        "gradient background, shadow, reflection, text, logo, watermark, distorted geometry"
    )
    candidate_paths: list[Path] = []
    try:
        for index in range(config.candidate_count):
            seed = config.seed + index
            generator = torch.Generator(device=config.device).manual_seed(seed)
            image = pipeline(
                prompt=full_prompt,
                negative_prompt=negative,
                generator=generator,
                num_inference_steps=config.inference_steps,
                guidance_scale=config.guidance_scale,
                width=config.width,
                height=config.height,
            ).images[0]
            path = config.output_dir / f"candidate_{index:02d}_seed_{seed}.png"
            image.save(path)
            candidate_paths.append(path)
    finally:
        del pipeline
        if config.device == "cuda":
            torch.cuda.empty_cache()

    metadata_path = config.output_dir / "generation.json"
    _write_json(
        metadata_path,
        {
            "config": asdict(config),
            "expanded_prompt": full_prompt,
            "negative_prompt": negative,
            "candidate_paths": [str(path) for path in candidate_paths],
            "torch_version": torch.__version__,
            "hip_version": torch.version.hip,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    )
    return GenerationResult(tuple(candidate_paths), metadata_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1425)
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--model", default="stabilityai/sdxl-turbo")
    return parser


def cli(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = generate_object_candidates(
        GenerationConfig(
            prompt=args.prompt,
            output_dir=args.output_dir,
            model_id=args.model,
            seed=args.seed,
            candidate_count=args.candidates,
        )
    )
    for path in result.candidate_paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
