"""Run the consolidated anchor-first video object-insertion MVP end to end."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .anchor_editing import AnchorEditingConfig, edit_anchor
    from .compose_video import Config as CompositionConfig
    from .compose_video import (
        MediaInfo,
        Placement,
        RunResult,
        build_trajectory,
        probe_video,
        run,
    )
    from .evaluation import evaluate_preencoding_manifest
    from .object_generation import GenerationConfig, generate_object_candidates
    from .object_masking import MaskingConfig, MaskingResult, prepare_object_asset
    from .segmentation import (
        PropagationResult,
        SegmentationConfig,
        extract_anchor_rgba,
        propagate_object_masks,
        segment_anchor,
    )
except ImportError:
    from anchor_editing import AnchorEditingConfig, edit_anchor
    from compose_video import Config as CompositionConfig
    from compose_video import (
        MediaInfo,
        Placement,
        RunResult,
        build_trajectory,
        probe_video,
        run,
    )
    from evaluation import evaluate_preencoding_manifest
    from object_generation import GenerationConfig, generate_object_candidates
    from object_masking import MaskingConfig, MaskingResult, prepare_object_asset
    from segmentation import (
        PropagationResult,
        SegmentationConfig,
        extract_anchor_rgba,
        propagate_object_masks,
        segment_anchor,
    )


DEFAULT_ROOT = Path("/workspace/video-insertion")


@dataclass(frozen=True)
class PipelineConfig:
    input_video: Path = DEFAULT_ROOT / "data/raw/input.mp4"
    output_dir: Path = DEFAULT_ROOT / "outputs/full_pipeline"
    object_prompt: str = "a small red vintage toy car"
    reference_asset: Path | None = None

    reference_model_id: str = "stabilityai/sdxl-turbo"
    seed: int = 1425
    candidate_count: int = 2

    placement_mode: str = "track_surface"
    center_norm: tuple[float, float] = (0.82, 0.31)
    size_norm: tuple[float, float] = (0.105, 0.090)
    rotation_deg: float = 0.0
    asset_anchor: str = "center"
    track_roi_norm: tuple[float, float, float, float] = (0.60, 0.08, 0.36, 0.36)
    keyframes_path: Path | None = None
    host_mask_dir: Path | None = None
    occluder_mask_dir: Path | None = None
    max_frames: int | None = None

    # The safe default creates a deterministic anchor. inpaint is the optional
    # ROCm adapter and uses the reference notebook's standard noise initialization.
    anchor_mode: str = "composite"
    anchor_model_id: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    anchor_steps: int = 30
    anchor_guidance: float = 7.5
    support_description: str = "the supporting surface visible in the scene"
    allow_anchor_fallback: bool = True

    anchor_segmentation: str = "auto"  # auto | sam2 | difference | provided
    mask_propagation: str = "auto"  # auto | sam2 | geometry
    sam2_model_id: str = "facebook/sam2.1-hiera-tiny"
    mask_confidence_threshold: float = 0.55

    preserve_audio: bool = True


@dataclass(frozen=True)
class PipelineResult:
    selected_reference: Path
    anchor_asset: Path
    anchor_object_mask: Path
    final_video: Path
    video_result: RunResult
    propagation: PropagationResult
    evaluation: Path
    manifest: Path


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _validate_prompt(prompt: str) -> str:
    value = prompt.strip()
    if not value:
        raise ValueError("Object prompt cannot be empty")
    lowered = f" {value.lower()} "
    forbidden = (" and add ", " also add ", " then add ", " and place another ")
    if any(token in lowered for token in forbidden):
        raise ValueError(
            "object_prompt must describe exactly one object. Location, motion, "
            "and additional scene edits belong in placement inputs, not this prompt."
        )
    return value


def _prepare_generated_reference(
    config: PipelineConfig,
) -> tuple[Path, MaskingResult, list[dict[str, Any]]]:
    raw_dir = config.output_dir / "reference/raw"
    masked_dir = config.output_dir / "reference/masked"
    generation = generate_object_candidates(
        GenerationConfig(
            prompt=config.object_prompt,
            output_dir=raw_dir,
            model_id=config.reference_model_id,
            seed=config.seed,
            candidate_count=config.candidate_count,
        )
    )
    candidates: list[tuple[float, MaskingResult, Path]] = []
    attempts: list[dict[str, Any]] = []
    for index, raw_path in enumerate(generation.candidate_paths):
        output_path = masked_dir / f"candidate_{index:02d}_rgba.png"
        try:
            result = prepare_object_asset(raw_path, output_path, MaskingConfig())
            coverage_score = max(0.0, 1.0 - abs(result.foreground_coverage - 0.33) / 0.33)
            candidates.append((coverage_score, result, raw_path))
            attempts.append(
                {
                    "raw": raw_path,
                    "rgba": result.rgba_path,
                    "coverage": result.foreground_coverage,
                    "score": coverage_score,
                    "status": "accepted",
                }
            )
        except Exception as exc:  # noqa: BLE001 - reject one candidate and continue
            attempts.append({"raw": raw_path, "status": "rejected", "error": str(exc)})
    if not candidates:
        raise RuntimeError(
            "Every generated reference failed alpha extraction. Inspect reference/raw, "
            "increase --candidates, or provide --asset with a transparent PNG."
        )
    _, selected, selected_raw = max(candidates, key=lambda item: item[0])
    selected_path = config.output_dir / "reference/selected_reference.png"
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(selected.rgba_path, selected_path)
    attempts.append({"selected_raw": selected_raw, "selected_reference": selected_path})
    return selected_path, selected, attempts


def _prepare_supplied_reference(
    config: PipelineConfig,
) -> tuple[Path, MaskingResult, list[dict[str, Any]]]:
    assert config.reference_asset is not None
    selected_path = config.output_dir / "reference/selected_reference.png"
    result = prepare_object_asset(config.reference_asset, selected_path, MaskingConfig())
    return selected_path, result, [
        {
            "source": config.reference_asset,
            "selected_reference": selected_path,
            "status": "accepted",
        }
    ]


def _read_first_frame(video_path: Path) -> Any:
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not decode the anchor frame from {video_path}")
    return frame


def _trajectory_payload(media: MediaInfo, placements: list[Placement]) -> dict[str, Any]:
    return {
        "version": 1,
        "coordinate_space": "source_pixels",
        "frame_size": [media.width, media.height],
        "frames": [asdict(placement) for placement in placements],
    }


def _mask_bounds(mask: np.ndarray) -> tuple[float, float, float, float]:
    points = cv2.findNonZero((mask > 0).astype(np.uint8))
    if points is None:
        raise ValueError("Anchor object mask is empty")
    x, y, width, height = cv2.boundingRect(points)
    return x + width / 2.0, y + height / 2.0, float(width), float(height)


def _rebase_trajectory_to_anchor_mask(
    placements: list[Placement],
    anchor_mask: np.ndarray,
) -> list[Placement]:
    """Preserve the segmented anchor's exact frame-zero pose during propagation."""

    if not placements:
        raise ValueError("Placement trajectory is empty")
    initial = placements[0]
    if initial.width <= 0 or initial.height <= 0:
        raise ValueError("Initial placement has invalid dimensions")
    object_x, object_y, object_width, object_height = _mask_bounds(anchor_mask)

    angle = math.radians(initial.rotation_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    delta_x = object_x - initial.center_x
    delta_y = object_y - initial.center_y
    local_x = cosine * delta_x + sine * delta_y
    local_y = -sine * delta_x + cosine * delta_y
    offset_x = local_x / initial.width
    offset_y = local_y / initial.height
    width_ratio = object_width / initial.width
    height_ratio = object_height / initial.height

    rebased: list[Placement] = []
    for placement in placements:
        current_angle = math.radians(placement.rotation_deg)
        current_cosine, current_sine = math.cos(current_angle), math.sin(current_angle)
        scaled_x = offset_x * placement.width
        scaled_y = offset_y * placement.height
        mapped_x = current_cosine * scaled_x - current_sine * scaled_y
        mapped_y = current_sine * scaled_x + current_cosine * scaled_y
        rebased.append(
            Placement(
                frame_index=placement.frame_index,
                center_x=placement.center_x + mapped_x,
                center_y=placement.center_y + mapped_y,
                width=placement.width * width_ratio,
                height=placement.height * height_ratio,
                rotation_deg=placement.rotation_deg - initial.rotation_deg,
                visible=placement.visible,
                confidence=placement.confidence,
                source=f"{placement.source}+anchor_pose",
                track_status=placement.track_status,
            )
        )
    return rebased


def _composition_config(
    config: PipelineConfig,
    asset: Path,
    trajectory_path: Path,
    output_video: Path,
    mask_dir: Path,
    report_path: Path,
    debug_path: Path | None,
    preserve_audio: bool,
    object_mask_dir: Path | None = None,
    write_budget_path: Path | None = None,
) -> CompositionConfig:
    return CompositionConfig(
        input_video=config.input_video,
        asset=asset,
        output_video=output_video,
        debug_video=debug_path,
        trajectory_output=None,
        report_output=report_path,
        mask_output_dir=mask_dir,
        occluder_mask_dir=config.occluder_mask_dir,
        object_mask_dir=object_mask_dir,
        write_budget_keyframes_path=write_budget_path,
        mode="keyframes",
        keyframes_path=trajectory_path,
        asset_anchor="center",
        max_frames=config.max_frames,
        preserve_audio=preserve_audio,
    )


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    started = time.time()
    prompt = _validate_prompt(config.object_prompt)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if not config.input_video.is_file():
        raise FileNotFoundError(f"Input video does not exist: {config.input_video}")
    device = _device()

    # Stage 1: explicit placement trajectory. Models may refine masks later,
    # but they never silently decide where the object moves.
    media = probe_video(config.input_video)
    placement_config = CompositionConfig(
        input_video=config.input_video,
        mode=config.placement_mode,
        center_norm=config.center_norm,
        size_norm=config.size_norm,
        rotation_deg=config.rotation_deg,
        track_roi_norm=config.track_roi_norm,
        keyframes_path=config.keyframes_path,
        host_mask_dir=config.host_mask_dir,
        max_frames=config.max_frames,
        preserve_audio=False,
    )
    placements, tracking_diagnostics = build_trajectory(placement_config, media)
    trajectory_path = config.output_dir / "trajectory_resolved.json"
    _write_json(trajectory_path, _trajectory_payload(media, placements))

    # Stage 2: resolve a clean RGBA identity reference.
    if config.reference_asset is None:
        selected_reference, masking_result, reference_attempts = _prepare_generated_reference(config)
        reference_backend = "sdxl_turbo_chroma"
    else:
        selected_reference, masking_result, reference_attempts = _prepare_supplied_reference(config)
        reference_backend = "supplied_rgba"

    # Stage 3: edit only the first frame. The hard-composite contract restores
    # all source pixels outside the placement mask after either backend.
    source_anchor = _read_first_frame(config.input_video)
    anchor_dir = config.output_dir / "anchor"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(anchor_dir / "source.png"), source_anchor)
    anchor_composition = CompositionConfig(
        input_video=config.input_video,
        asset=selected_reference,
        mode="static",
        center_norm=config.center_norm,
        size_norm=config.size_norm,
        rotation_deg=config.rotation_deg,
        asset_anchor=config.asset_anchor,
        preserve_audio=False,
    )
    anchor_result = edit_anchor(
        source_anchor,
        selected_reference,
        placements[0],
        prompt,
        anchor_composition,
        AnchorEditingConfig(
            mode=config.anchor_mode,
            model_id=config.anchor_model_id,
            seed=config.seed,
            inference_steps=config.anchor_steps,
            guidance_scale=config.anchor_guidance,
            support_description=config.support_description,
            allow_composite_fallback=config.allow_anchor_fallback,
        ),
        device=device,
    )
    cv2.imwrite(str(anchor_dir / "edited.png"), anchor_result.edited_bgr)
    cv2.imwrite(str(anchor_dir / "placement_mask.png"), anchor_result.placement_mask)

    # Stage 4a: the deterministic anchor alpha is authoritative. Diffusion
    # anchors are segmented with SAM2 when available, then difference fallback.
    if (
        anchor_result.object_seed_mask is not None
        and config.anchor_segmentation in {"auto", "provided"}
    ):
        anchor_mask = anchor_result.object_seed_mask
        segmentation_metadata = {
            "backend": "exact_transformed_alpha",
            "reason": "deterministic anchor already has authoritative alpha",
        }
    else:
        segmentation_mode = (
            "difference" if config.anchor_segmentation == "provided" else config.anchor_segmentation
        )
        anchor_mask, segmentation_metadata = segment_anchor(
            source_anchor,
            anchor_result.edited_bgr,
            anchor_result.placement_mask,
            SegmentationConfig(
                mode=segmentation_mode,
                model_id=config.sam2_model_id,
                confidence_threshold=config.mask_confidence_threshold,
            ),
            prompt=prompt,
            device=device,
        )
    anchor_mask_path = anchor_dir / "object_mask.png"
    cv2.imwrite(str(anchor_mask_path), anchor_mask)
    anchor_asset = extract_anchor_rgba(
        anchor_result.edited_bgr,
        anchor_mask,
        anchor_dir / "object_rgba.png",
        padding=0,
    )
    render_placements = _rebase_trajectory_to_anchor_mask(placements, anchor_mask)
    render_trajectory_path = config.output_dir / "render_trajectory.json"
    _write_json(render_trajectory_path, _trajectory_payload(media, render_placements))
    _write_json(
        anchor_dir / "anchor.json",
        {
            "editing": {"backend": anchor_result.backend, **anchor_result.metadata},
            "segmentation": segmentation_metadata,
        },
    )

    # Stage 4b: rough appearance propagation follows the explicit trajectory.
    # It produces exact geometric masks that are the fail-safe for SAM2.
    rough_dir = config.output_dir / "rough"
    rough_config = _composition_config(
        config,
        anchor_asset,
        render_trajectory_path,
        rough_dir / "rough.mp4",
        rough_dir / "masks",
        rough_dir / "composition_report.json",
        None,
        preserve_audio=False,
        write_budget_path=trajectory_path,
    )
    run(rough_config)
    rough_anchor_mask = cv2.imread(
        str(rough_dir / "masks/object/00000.png"), cv2.IMREAD_GRAYSCALE
    )
    if rough_anchor_mask is None:
        raise RuntimeError("Rough render did not produce its anchor object mask")

    propagation_mode = "provided" if config.mask_propagation == "geometry" else config.mask_propagation
    propagation = propagate_object_masks(
        rough_dir / "rough.mp4",
        rough_anchor_mask,
        rough_dir / "masks/object",
        config.output_dir / "propagated_object_masks",
        SegmentationConfig(
            mode=propagation_mode,
            model_id=config.sam2_model_id,
            confidence_threshold=config.mask_confidence_threshold,
        ),
        prompt=prompt,
        device=device,
    )

    # Stage 5: source occlusion masks are applied after mask propagation. Final
    # composition writes all four masks and asserts exact background equality.
    final_mask_dir = config.output_dir / "masks"
    final_report = config.output_dir / "composition_report.json"
    final_config = _composition_config(
        config,
        anchor_asset,
        render_trajectory_path,
        config.output_dir / "final.mp4",
        final_mask_dir,
        final_report,
        config.output_dir / "debug_overlay.mp4",
        preserve_audio=config.preserve_audio,
        object_mask_dir=propagation.mask_dir,
        write_budget_path=trajectory_path,
    )
    video_result = run(final_config)
    evaluation_path = evaluate_preencoding_manifest(
        final_report,
        final_mask_dir / "object",
        final_mask_dir / "evaluation_background",
        config.output_dir / "evaluation.json",
    )

    manifest = config.output_dir / "pipeline_manifest.json"
    _write_json(
        manifest,
        {
            "pipeline": "anchor_first_video_object_insertion_v3",
            "config": asdict(config),
            "device": device,
            "stages": {
                "placement": {
                    "backend": config.placement_mode,
                    "trajectory": trajectory_path,
                    "render_trajectory": render_trajectory_path,
                    "tracking": tracking_diagnostics,
                },
                "reference": {
                    "backend": reference_backend,
                    "selected": selected_reference,
                    "masking": asdict(masking_result),
                    "attempts": reference_attempts,
                },
                "anchor": {
                    "backend": anchor_result.backend,
                    "edited": anchor_dir / "edited.png",
                    "object_mask": anchor_mask_path,
                    "object_rgba": anchor_asset,
                    "segmentation": segmentation_metadata,
                },
                "propagation": {
                    "backend": propagation.backend,
                    "mask_dir": propagation.mask_dir,
                    "metadata": propagation.metadata_path,
                    "corrections": propagation.corrections,
                },
                "occlusion": {
                    "backend": "provided_masks" if config.occluder_mask_dir else "none",
                    "mask_dir": config.occluder_mask_dir,
                },
                "composition": {
                    "contract": "four_mask_hard_composite_v2",
                    "video": video_result.output_video,
                    "masks": final_mask_dir,
                    "report": video_result.report_output,
                    "evaluation": evaluation_path,
                },
            },
            "explicit_non_claims": [
                "No prompt-only depth ordering",
                "No per-frame diffusion regeneration",
                "No custom dual-anchor UNet attention in the reliable core",
                "SAM2 is mask refinement, not trajectory inference",
            ],
            "elapsed_seconds": time.time() - started,
        },
    )
    return PipelineResult(
        selected_reference,
        anchor_asset,
        anchor_mask_path,
        video_result.output_video,
        video_result,
        propagation,
        evaluation_path,
        manifest,
    )


def _pair(values: Sequence[float]) -> tuple[float, float]:
    return float(values[0]), float(values[1])


def _quad(values: Sequence[float]) -> tuple[float, float, float, float]:
    return tuple(float(value) for value in values)  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PipelineConfig.input_video)
    parser.add_argument("--output-dir", type=Path, default=PipelineConfig.output_dir)
    parser.add_argument("--prompt", dest="object_prompt", default=PipelineConfig.object_prompt)
    parser.add_argument("--asset", dest="reference_asset", type=Path)
    parser.add_argument("--reference-model", default=PipelineConfig.reference_model_id)
    parser.add_argument("--seed", type=int, default=PipelineConfig.seed)
    parser.add_argument("--candidates", type=int, default=PipelineConfig.candidate_count)
    parser.add_argument(
        "--mode",
        dest="placement_mode",
        choices=("static", "keyframes", "track_surface", "host_relative"),
        default=PipelineConfig.placement_mode,
    )
    parser.add_argument("--center", nargs=2, type=float, default=PipelineConfig.center_norm)
    parser.add_argument("--size", nargs=2, type=float, default=PipelineConfig.size_norm)
    parser.add_argument("--rotation", type=float, default=PipelineConfig.rotation_deg)
    parser.add_argument(
        "--asset-anchor",
        choices=("center", "bottom_center"),
        default=PipelineConfig.asset_anchor,
    )
    parser.add_argument("--track-roi", nargs=4, type=float, default=PipelineConfig.track_roi_norm)
    parser.add_argument("--keyframes", dest="keyframes_path", type=Path)
    parser.add_argument("--host-mask-dir", type=Path)
    parser.add_argument("--occluder-mask-dir", type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--anchor-mode",
        choices=("composite", "inpaint"),
        default=PipelineConfig.anchor_mode,
    )
    parser.add_argument("--anchor-model", default=PipelineConfig.anchor_model_id)
    parser.add_argument("--anchor-steps", type=int, default=PipelineConfig.anchor_steps)
    parser.add_argument("--anchor-guidance", type=float, default=PipelineConfig.anchor_guidance)
    parser.add_argument(
        "--support-description",
        default=PipelineConfig.support_description,
    )
    parser.add_argument(
        "--strict-anchor",
        action="store_true",
        help="Fail instead of falling back to a 2D composite when inpainting is unusable",
    )
    parser.add_argument(
        "--anchor-segmentation",
        choices=("auto", "sam2", "difference", "provided"),
        default=PipelineConfig.anchor_segmentation,
    )
    parser.add_argument(
        "--mask-propagation",
        choices=("auto", "sam2", "geometry"),
        default=PipelineConfig.mask_propagation,
    )
    parser.add_argument("--sam2-model", default=PipelineConfig.sam2_model_id)
    parser.add_argument(
        "--mask-confidence", type=float, default=PipelineConfig.mask_confidence_threshold
    )
    parser.add_argument("--no-audio", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        input_video=args.input,
        output_dir=args.output_dir,
        object_prompt=args.object_prompt,
        reference_asset=args.reference_asset,
        reference_model_id=args.reference_model,
        seed=args.seed,
        candidate_count=args.candidates,
        placement_mode=args.placement_mode,
        center_norm=_pair(args.center),
        size_norm=_pair(args.size),
        rotation_deg=args.rotation,
        asset_anchor=args.asset_anchor,
        track_roi_norm=_quad(args.track_roi),
        keyframes_path=args.keyframes_path,
        host_mask_dir=args.host_mask_dir,
        occluder_mask_dir=args.occluder_mask_dir,
        max_frames=args.max_frames,
        anchor_mode=args.anchor_mode,
        anchor_model_id=args.anchor_model,
        anchor_steps=args.anchor_steps,
        anchor_guidance=args.anchor_guidance,
        support_description=args.support_description,
        allow_anchor_fallback=not args.strict_anchor,
        anchor_segmentation=args.anchor_segmentation,
        mask_propagation=args.mask_propagation,
        sam2_model_id=args.sam2_model,
        mask_confidence_threshold=args.mask_confidence,
        preserve_audio=not args.no_audio,
    )


def cli(argv: Sequence[str] | None = None) -> int:
    config = config_from_args(build_parser().parse_args(argv))
    result = run_pipeline(config)
    print(f"Reference: {result.selected_reference}")
    print(f"Anchor object: {result.anchor_asset}")
    print(f"Propagation backend: {result.propagation.backend}")
    print(f"Final video: {result.final_video}")
    print(f"Evaluation: {result.evaluation}")
    print(f"Manifest: {result.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
