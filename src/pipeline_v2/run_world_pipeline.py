"""Run the validated world-space insertion stages with resumable contracts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class PipelinePaths:
    root: Path

    @property
    def timeline(self) -> Path:
        return self.root / "timeline.npz"

    @property
    def tracking(self) -> Path:
        return self.root / "foreground_tracking"

    @property
    def generated_asset(self) -> Path:
        return self.root / "generated_asset" / "object.glb"

    @property
    def keyframe_render(self) -> Path:
        return self.root / "keyframe_render"

    @property
    def ordering(self) -> Path:
        return self.root / "semantic_ordering"

    @property
    def full_render(self) -> Path:
        return self.root / "full_render"

    @property
    def final_video(self) -> Path:
        return self.root / "final.mp4"

    @property
    def manifest(self) -> Path:
        return self.root / "world_pipeline_manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the geometry-first insertion pipeline from an existing "
            "MapAnything reconstruction and fitted support plane."
        )
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--plane", type=Path, required=True)
    asset_input = parser.add_mutually_exclusive_group(required=True)
    asset_input.add_argument(
        "--asset",
        type=Path,
        help="Existing GLB/glTF for geometry-only ablations.",
    )
    asset_input.add_argument(
        "--prompt",
        help="Blind text prompt used to generate the inserted 3D object.",
    )
    parser.add_argument("--asset-seed", type=int, default=1425)
    parser.add_argument("--asset-guidance-scale", type=float, default=15.0)
    parser.add_argument("--asset-karras-steps", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--foreground-box",
        type=float,
        nargs=4,
        action="append",
        metavar=("X0", "Y0", "X1", "Y1"),
        help="First-frame normalized occluder box; repeat for multiple objects.",
    )
    parser.add_argument(
        "--foreground-mask-dir",
        type=Path,
        help="Reuse an existing full-resolution foreground mask directory.",
    )
    parser.add_argument(
        "--keyframe-ordering",
        type=Path,
        help="Reuse an existing semantic_composite_manifest.json.",
    )
    parser.add_argument("--anchor-u", type=float, default=0.36)
    parser.add_argument("--anchor-v", type=float, default=0.78)
    parser.add_argument("--object-width", type=float, default=1.6)
    parser.add_argument("--yaw-offset-degrees", type=float, default=15.0)
    parser.add_argument("--ground-offset", type=float, default=-0.003)
    parser.add_argument("--cycles-samples", type=int, default=24)
    parser.add_argument("--sam2-model-id", default="facebook/sam2.1-hiera-tiny")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def video_metadata(path: Path) -> tuple[int, float, int, int]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if min(frame_count, width, height) <= 0 or fps <= 0:
        raise RuntimeError(f"Could not read video metadata from {path}")
    return frame_count, fps, width, height


def reconstruction_count(path: Path) -> int:
    data = np.load(path)
    required = {"camera_poses", "intrinsics", "frame_paths"}
    missing = required - set(data.files)
    if missing:
        raise RuntimeError(f"Reconstruction is missing {sorted(missing)}")
    count = len(data["camera_poses"])
    if count < 2 or len(data["intrinsics"]) != count or len(data["frame_paths"]) != count:
        raise RuntimeError("Reconstruction arrays have inconsistent frame counts")
    return count


def validate_plane(path: Path) -> None:
    with path.open() as file:
        plane = json.load(file)
    normal = np.asarray(plane.get("normal"), dtype=np.float64)
    if normal.shape != (3,) or not np.isfinite(normal).all():
        raise RuntimeError("Plane JSON must contain a finite three-vector normal")
    if abs(np.linalg.norm(normal) - 1.0) > 0.05:
        raise RuntimeError("Plane normal must be unit length")
    if not np.isfinite(float(plane.get("offset"))):
        raise RuntimeError("Plane JSON must contain a finite offset")


def validate_inputs(
    args: argparse.Namespace, *, require_asset: bool = True
) -> tuple[int, int]:
    for label, path in (
        ("video", args.video),
        ("reconstruction", args.reconstruction),
        ("plane", args.plane),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if require_asset and not args.asset.is_file():
        raise FileNotFoundError(f"asset does not exist: {args.asset}")
    if args.asset.suffix.lower() not in {".glb", ".gltf"}:
        raise RuntimeError("World pipeline requires a GLB or glTF asset")
    if not (0.0 <= args.anchor_u <= 1.0 and 0.0 <= args.anchor_v <= 1.0):
        raise RuntimeError("Anchor coordinates must be normalized to [0, 1]")
    if args.object_width <= 0 or args.cycles_samples <= 0:
        raise RuntimeError("Object width and Cycles samples must be positive")
    if (args.foreground_mask_dir is None) != (args.keyframe_ordering is None):
        raise RuntimeError(
            "--foreground-mask-dir and --keyframe-ordering must be supplied together"
        )
    if args.foreground_mask_dir is None and not args.foreground_box:
        raise RuntimeError(
            "Supply at least one --foreground-box, or reuse both an existing "
            "--foreground-mask-dir and --keyframe-ordering"
        )
    if args.foreground_mask_dir is not None:
        if not args.foreground_mask_dir.is_dir():
            raise FileNotFoundError(args.foreground_mask_dir)
        if not args.keyframe_ordering.is_file():
            raise FileNotFoundError(args.keyframe_ordering)
    validate_plane(args.plane)
    frame_count, _, _, _ = video_metadata(args.video)
    keyframe_count = reconstruction_count(args.reconstruction)
    return frame_count, keyframe_count


def count_files(directory: Path, pattern: str) -> int:
    return len(list(directory.glob(pattern))) if directory.is_dir() else 0


def manifest_frame_contract(
    path: Path,
    expected_count: int,
    *,
    require_zero_background_l1: bool = False,
) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open() as file:
            data = json.load(file)
        if "frames" in data:
            frames = data["frames"]
            if len(frames) != expected_count:
                return False
            if require_zero_background_l1 and any(
                float(record.get("back_l1_outside_visible_alpha", -1.0)) != 0.0
                for record in frames
            ):
                return False
            return True
        return int(data["frame_count"]) == expected_count
    except (OSError, ValueError, KeyError, TypeError):
        return False


def completed_contracts(
    paths: PipelinePaths, frame_count: int, keyframe_count: int
) -> dict[str, bool]:
    timeline_ok = False
    if paths.timeline.is_file():
        try:
            timeline_ok = len(np.load(paths.timeline)["camera_poses"]) == frame_count
        except (OSError, KeyError, ValueError):
            timeline_ok = False
    return {
        "timeline": timeline_ok,
        "tracking": (
            count_files(paths.tracking / "full_masks", "*.png") == frame_count
            and count_files(paths.tracking / "selected_masks", "*.png")
            == keyframe_count
            and manifest_frame_contract(
                paths.tracking / "tracking_manifest.json", frame_count
            )
        ),
        "keyframe_render": (
            count_files(paths.keyframe_render / "rgba", "frame_*.png")
            == keyframe_count
            and count_files(paths.keyframe_render / "depth", "*.exr")
            == keyframe_count
            and manifest_frame_contract(
                paths.keyframe_render / "render_manifest.json", keyframe_count
            )
        ),
        "ordering": manifest_frame_contract(
            paths.ordering / "semantic_composite_manifest.json", keyframe_count
        ),
        "full_render": (
            count_files(paths.full_render / "rgba", "frame_*.png") == frame_count
            and manifest_frame_contract(
                paths.full_render / "render_manifest.json", frame_count
            )
        ),
        "compose": paths.final_video.is_file()
        and manifest_frame_contract(
            paths.final_video.with_suffix(".json"),
            frame_count,
            require_zero_background_l1=True,
        ),
    }


def run_command(command: list[str], log_path: Path, dry_run: bool) -> None:
    printable = " ".join(command)
    print(f"$ {printable}", flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    print(f"  log: {log_path}", flush=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError("Could not capture stage output")
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"Stage failed with exit code {return_code}. See {log_path}"
        )


def file_identity(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def directory_identity(path: Path, pattern: str = "*.png") -> dict[str, object]:
    digest = hashlib.sha256()
    files = sorted(path.glob(pattern))
    for item in files:
        stat = item.stat()
        digest.update(str(item.relative_to(path)).encode())
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
    return {
        "path": str(path.resolve()),
        "count": len(files),
        "digest": digest.hexdigest(),
    }


def signature(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def stage_signatures(
    args: argparse.Namespace,
    mask_dir: Path,
    ordering_path: Path,
) -> dict[str, str]:
    video = file_identity(args.video)
    reconstruction = file_identity(args.reconstruction)
    plane = file_identity(args.plane)
    if args.prompt is None:
        asset = file_identity(args.asset)
    else:
        asset = {
            "generated_from_prompt": args.prompt,
            "backend": "openai_shap_e_text300M",
            "seed": args.asset_seed,
            "guidance_scale": args.asset_guidance_scale,
            "karras_steps": args.asset_karras_steps,
        }
    placement = {
        "anchor_uv": [args.anchor_u, args.anchor_v],
        "object_width": args.object_width,
        "yaw_offset_degrees": args.yaw_offset_degrees,
        "ground_offset": args.ground_offset,
    }
    timeline = signature(
        {"video": video, "reconstruction": reconstruction, "mode": "smooth"}
    )
    if args.foreground_mask_dir is None:
        tracking = signature(
            {
                "video": video,
                "reconstruction": reconstruction,
                "boxes": args.foreground_box,
                "model": args.sam2_model_id,
            }
        )
        ordering_input = {"tracking": tracking}
    else:
        tracking = signature(directory_identity(mask_dir))
        ordering_input = {"external_ordering": file_identity(ordering_path)}
    keyframe_render = signature(
        {
            "reconstruction": reconstruction,
            "plane": plane,
            "asset": asset,
            "placement": placement,
            "depth": True,
        }
    )
    ordering = signature(
        {
            "reconstruction": reconstruction,
            "keyframe_render": keyframe_render,
            **ordering_input,
        }
    )
    full_render = signature(
        {
            "timeline": timeline,
            "plane": plane,
            "asset": asset,
            "placement": placement,
            "shadow_catcher": True,
            "cycles_samples": args.cycles_samples,
        }
    )
    compose = signature(
        {
            "video": video,
            "timeline": timeline,
            "tracking": tracking,
            "ordering": ordering,
            "full_render": full_render,
        }
    )
    return {
        "asset_generation": signature(asset),
        "timeline": timeline,
        "tracking": tracking,
        "keyframe_render": keyframe_render,
        "ordering": ordering,
        "full_render": full_render,
        "compose": compose,
    }


def clean_stage(name: str, paths: PipelinePaths) -> None:
    directories = {
        "tracking": paths.tracking,
        "keyframe_render": paths.keyframe_render,
        "ordering": paths.ordering,
        "full_render": paths.full_render,
    }
    if name in directories:
        shutil.rmtree(directories[name], ignore_errors=True)
    elif name == "asset_generation":
        shutil.rmtree(paths.generated_asset.parent, ignore_errors=True)
    elif name == "timeline":
        paths.timeline.unlink(missing_ok=True)
        paths.timeline.with_suffix(".json").unlink(missing_ok=True)
    elif name == "compose":
        paths.final_video.unlink(missing_ok=True)
        paths.final_video.with_suffix(".json").unlink(missing_ok=True)
        paths.final_video.with_name(
            f"{paths.final_video.stem}_contact_sheet.jpg"
        ).unlink(missing_ok=True)


def write_manifest(
    path: Path,
    args: argparse.Namespace,
    statuses: dict[str, str],
    signatures: dict[str, str],
    error: str | None = None,
) -> None:
    payload = {
        "contract": "world_space_video_insertion_v1",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "video": str(args.video),
            "reconstruction": str(args.reconstruction),
            "plane": str(args.plane),
            "asset": str(args.asset),
            "prompt": args.prompt,
            "asset_source": "generated" if args.prompt is not None else "external",
        },
        "placement": {
            "anchor_uv": [args.anchor_u, args.anchor_v],
            "object_width": args.object_width,
            "yaw_offset_degrees": args.yaw_offset_degrees,
            "ground_offset": args.ground_offset,
        },
        "foreground": {
            "boxes": args.foreground_box,
            "external_mask_dir": (
                str(args.foreground_mask_dir) if args.foreground_mask_dir else None
            ),
        },
        "stages": statuses,
        "stage_signatures": signatures,
        "error": error,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        json.dump(payload, file, indent=2)


def main() -> None:
    args = parse_args()
    paths = PipelinePaths(args.output_dir)
    if args.prompt is not None:
        args.asset = paths.generated_asset
    frame_count, keyframe_count = validate_inputs(
        args, require_asset=args.prompt is None
    )
    paths.root.mkdir(parents=True, exist_ok=True)
    script_dir = Path(__file__).resolve().parent
    python = sys.executable
    blender = shutil.which(args.blender) or args.blender
    contracts = {
        "asset_generation": (
            args.prompt is None
            or (
                paths.generated_asset.is_file()
                and paths.generated_asset.stat().st_size >= 256
            )
        ),
        **completed_contracts(paths, frame_count, keyframe_count),
    }
    statuses = {name: "pending" for name in contracts}

    external_foreground = args.foreground_mask_dir is not None
    mask_dir = args.foreground_mask_dir or paths.tracking / "full_masks"
    selected_mask_dir = paths.tracking / "selected_masks"
    ordering_path = args.keyframe_ordering or (
        paths.ordering / "semantic_composite_manifest.json"
    )
    signatures = stage_signatures(args, mask_dir, ordering_path)
    previous_signatures: dict[str, str] = {}
    if args.resume and paths.manifest.is_file():
        try:
            with paths.manifest.open() as file:
                previous_signatures = json.load(file).get("stage_signatures", {})
        except (OSError, ValueError, TypeError):
            previous_signatures = {}
    if external_foreground:
        statuses["tracking"] = "external"
        statuses["keyframe_render"] = "not_required"
        statuses["ordering"] = "external"
    if args.prompt is None:
        statuses["asset_generation"] = "external"

    stages: list[tuple[str, list[str], Callable[[], bool]]] = []
    if args.prompt is not None:
        stages.append(
            (
                "asset_generation",
                [
                    python,
                    str(script_dir / "generate_text_asset.py"),
                    "--prompt",
                    args.prompt,
                    "--output",
                    str(paths.generated_asset),
                    "--seed",
                    str(args.asset_seed),
                    "--guidance-scale",
                    str(args.asset_guidance_scale),
                    "--karras-steps",
                    str(args.asset_karras_steps),
                    "--device",
                    args.device,
                ],
                lambda: (
                    paths.generated_asset.is_file()
                    and paths.generated_asset.stat().st_size >= 256
                ),
            )
        )
    stages.append(
        (
            "timeline",
            [
                python,
                str(script_dir / "prepare_full_timeline.py"),
                "--reconstruction",
                str(args.reconstruction),
                "--video",
                str(args.video),
                "--output",
                str(paths.timeline),
                "--pose-interpolation",
                "smooth",
            ],
            lambda: completed_contracts(paths, frame_count, keyframe_count)["timeline"],
        )
    )
    if not external_foreground:
        tracking_command = [
            python,
            str(script_dir / "track_sam2_foreground.py"),
            "--video",
            str(args.video),
            "--reconstruction",
            str(args.reconstruction),
            "--output-dir",
            str(paths.tracking),
            "--model-id",
            args.sam2_model_id,
            "--device",
            args.device,
        ]
        for box in args.foreground_box:
            tracking_command += ["--box-normalized", *(str(value) for value in box)]
        stages.append(
            (
                "tracking",
                tracking_command,
                lambda: completed_contracts(paths, frame_count, keyframe_count)[
                    "tracking"
                ],
            )
        )
        stages.extend(
            [
                (
                    "keyframe_render",
                    [
                        blender,
                        "-b",
                        "--python",
                        str(script_dir / "render_blender.py"),
                        "--",
                        "--reconstruction",
                        str(args.reconstruction),
                        "--plane",
                        str(args.plane),
                        "--asset",
                        str(args.asset),
                        "--output-dir",
                        str(paths.keyframe_render),
                        "--anchor-u",
                        str(args.anchor_u),
                        "--anchor-v",
                        str(args.anchor_v),
                        "--object-width",
                        str(args.object_width),
                        "--yaw-offset-degrees",
                        str(args.yaw_offset_degrees),
                        "--ground-offset",
                        str(args.ground_offset),
                    ],
                    lambda: completed_contracts(paths, frame_count, keyframe_count)[
                        "keyframe_render"
                    ],
                ),
                (
                    "ordering",
                    [
                        python,
                        str(script_dir / "semantic_composite.py"),
                        "--reconstruction",
                        str(args.reconstruction),
                        "--render-dir",
                        str(paths.keyframe_render),
                        "--foreground-mask-dir",
                        str(selected_mask_dir),
                        "--output-dir",
                        str(paths.ordering),
                    ],
                    lambda: completed_contracts(paths, frame_count, keyframe_count)[
                        "ordering"
                    ],
                ),
            ]
        )
    stages.extend(
        [
            (
                "full_render",
                [
                    blender,
                    "-b",
                    "--python",
                    str(script_dir / "render_blender.py"),
                    "--",
                    "--reconstruction",
                    str(paths.timeline),
                    "--plane",
                    str(args.plane),
                    "--asset",
                    str(args.asset),
                    "--output-dir",
                    str(paths.full_render),
                    "--anchor-u",
                    str(args.anchor_u),
                    "--anchor-v",
                    str(args.anchor_v),
                    "--object-width",
                    str(args.object_width),
                    "--yaw-offset-degrees",
                    str(args.yaw_offset_degrees),
                    "--ground-offset",
                    str(args.ground_offset),
                    "--shadow-catcher",
                    "--cycles-samples",
                    str(args.cycles_samples),
                    "--no-depth",
                ],
                lambda: completed_contracts(paths, frame_count, keyframe_count)[
                    "full_render"
                ],
            ),
            (
                "compose",
                [
                    python,
                    str(script_dir / "compose_full_video.py"),
                    "--video",
                    str(args.video),
                    "--timeline",
                    str(paths.timeline),
                    "--render-dir",
                    str(paths.full_render),
                    "--foreground-mask-dir",
                    str(mask_dir),
                    "--keyframe-ordering",
                    str(ordering_path),
                    "--output",
                    str(paths.final_video),
                ],
                lambda: completed_contracts(paths, frame_count, keyframe_count)[
                    "compose"
                ],
            ),
        ]
    )

    try:
        for name, command, validator in stages:
            if (
                args.resume
                and contracts.get(name, False)
                and previous_signatures.get(name) == signatures[name]
            ):
                statuses[name] = "reused"
                print(f"[{name}] reusing validated outputs")
                continue
            statuses[name] = "running"
            write_manifest(paths.manifest, args, statuses, signatures)
            if not args.dry_run:
                clean_stage(name, paths)
            run_command(command, paths.root / "logs" / f"{name}.log", args.dry_run)
            if not args.dry_run and not validator():
                raise RuntimeError(f"{name} completed without satisfying its contract")
            statuses[name] = "planned" if args.dry_run else "complete"
            write_manifest(paths.manifest, args, statuses, signatures)
    except Exception as error:
        write_manifest(
            paths.manifest, args, statuses, signatures, error=str(error)
        )
        raise

    print(f"Final video: {paths.final_video}")
    print(f"Pipeline manifest: {paths.manifest}")


if __name__ == "__main__":
    main()
