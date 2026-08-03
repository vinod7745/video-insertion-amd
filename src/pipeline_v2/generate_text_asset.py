"""Generate a GLB from text with Shap-E for blind world-space insertion."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _create_mesh_decode_cameras(np, torch, camera_type, batch_type, device):
    origins = []
    xs = []
    ys = []
    zs = []
    for theta in np.linspace(0, 2 * np.pi, num=20):
        z = np.array([np.sin(theta), np.cos(theta), -0.5])
        z /= np.linalg.norm(z)
        origin = -z * 4
        x = np.array([np.cos(theta), -np.sin(theta), 0.0])
        y = np.cross(z, x)
        origins.append(origin)
        xs.append(x)
        ys.append(y)
        zs.append(z)
    return batch_type(
        shape=(1, len(xs)),
        flat_camera=camera_type(
            origin=torch.from_numpy(np.stack(origins)).float().to(device),
            x=torch.from_numpy(np.stack(xs)).float().to(device),
            y=torch.from_numpy(np.stack(ys)).float().to(device),
            z=torch.from_numpy(np.stack(zs)).float().to(device),
            width=2,
            height=2,
            x_fov=0.7,
            y_fov=0.7,
        ),
    )


def validate_generated_glb(path: Path) -> None:
    if path.suffix.lower() != ".glb":
        raise ValueError("Generated asset output must use the .glb extension")
    if not path.is_file() or path.stat().st_size < 256:
        raise RuntimeError(f"Generated GLB is missing or invalid: {path}")


def generate_text_asset(
    prompt: str,
    output: Path,
    *,
    seed: int = 1425,
    guidance_scale: float = 15.0,
    karras_steps: int = 64,
    device_name: str = "cuda",
) -> Path:
    if not prompt.strip():
        raise ValueError("Object prompt cannot be empty")
    if guidance_scale <= 0 or karras_steps <= 0:
        raise ValueError("Guidance scale and Karras steps must be positive")

    try:
        import numpy as np
        import torch
        import trimesh
        from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
        from shap_e.diffusion.sample import sample_latents
        from shap_e.models.nn.camera import (
            DifferentiableCameraBatch,
            DifferentiableProjectiveCamera,
        )
        from shap_e.models.download import load_config, load_model
        from shap_e.models.transmitter.base import Transmitter
        from shap_e.util.collections import AttrDict
    except ImportError as exc:
        raise RuntimeError(
            "Text-to-3D generation requires Shap-E and trimesh. Install Shap-E "
            "inside the ROCm virtual environment before running blind inference."
        ) from exc

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU is unavailable to PyTorch")
    device = torch.device(device_name)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    output.parent.mkdir(parents=True, exist_ok=True)
    ply_path = output.with_suffix(".ply")
    obj_path = output.with_suffix(".obj")

    transmitter = load_model("transmitter", device=device)
    model = load_model("text300M", device=device)
    diffusion = diffusion_from_config(load_config("diffusion"))
    try:
        latents = sample_latents(
            batch_size=1,
            model=model,
            diffusion=diffusion,
            guidance_scale=guidance_scale,
            model_kwargs={"texts": [prompt]},
            progress=True,
            clip_denoised=True,
            use_fp16=device.type == "cuda",
            use_karras=True,
            karras_steps=karras_steps,
            sigma_min=1e-3,
            sigma_max=160,
            s_churn=0,
        )
        latent = latents[0]
        cameras = _create_mesh_decode_cameras(
            np,
            torch,
            DifferentiableProjectiveCamera,
            DifferentiableCameraBatch,
            latent.device,
        )
        with torch.no_grad():
            decoded = transmitter.renderer.render_views(
                AttrDict(cameras=cameras),
                params=(
                    transmitter.encoder
                    if isinstance(transmitter, Transmitter)
                    else transmitter
                ).bottleneck_to_params(latent[None]),
                options=AttrDict(rendering_mode="stf", render_with_direction=False),
            )
        generated = decoded.raw_meshes[0].tri_mesh()
        with ply_path.open("wb") as file:
            generated.write_ply(file)
        with obj_path.open("w") as file:
            generated.write_obj(file)
    finally:
        del model
        del transmitter
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mesh = trimesh.load(ply_path, force="mesh", process=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if len(mesh.vertices) < 8 or len(mesh.faces) < 8:
        raise RuntimeError("Shap-E produced an empty or degenerate mesh")
    if not np.isfinite(mesh.vertices).all():
        raise RuntimeError("Shap-E mesh contains non-finite vertices")
    mesh.remove_unreferenced_vertices()
    mesh.export(output, file_type="glb")
    validate_generated_glb(output)

    metadata = {
        "contract": "blind_text_to_3d_asset_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt": prompt,
        "backend": "openai_shap_e_text300M",
        "seed": seed,
        "guidance_scale": guidance_scale,
        "karras_steps": karras_steps,
        "device": str(device),
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "glb": str(output),
        "ply": str(ply_path),
        "obj": str(obj_path),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1425)
    parser.add_argument("--guidance-scale", type=float, default=15.0)
    parser.add_argument("--karras-steps", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = generate_text_asset(
        args.prompt,
        args.output,
        seed=args.seed,
        guidance_scale=args.guidance_scale,
        karras_steps=args.karras_steps,
        device_name=args.device,
    )
    print(f"Generated asset: {output}")
    print(f"Manifest: {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
