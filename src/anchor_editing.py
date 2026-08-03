"""Stage 3: create one edited anchor frame and preserve its background exactly."""

from __future__ import annotations

import gc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .compose_video import Config as CompositionConfig
    from .compose_video import Placement, composite_frame, load_asset
except ImportError:
    from compose_video import Config as CompositionConfig
    from compose_video import Placement, composite_frame, load_asset


@dataclass(frozen=True)
class AnchorEditingConfig:
    mode: str = "auto"  # auto | composite | inpaint
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    seed: int = 1425
    inference_steps: int = 30
    guidance_scale: float = 7.5
    crop_size: int = 512
    crop_margin: float = 1.8
    feather_inside_px: float = 5.0
    ip_adapter_repo: str = "h94/IP-Adapter"
    ip_adapter_weight: str = "ip-adapter_sd15.bin"
    ip_adapter_scale: float = 0.72
    use_ip_adapter: bool = True
    support_description: str = "the supporting surface visible in the scene"
    allow_composite_fallback: bool = True


@dataclass(frozen=True)
class AnchorResult:
    edited_bgr: np.ndarray
    placement_mask: np.ndarray
    object_seed_mask: np.ndarray | None
    backend: str
    metadata: dict[str, Any]


def placement_mask(shape: tuple[int, int], placement: Placement) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    corners = cv2.boxPoints(
        ((placement.center_x, placement.center_y), (placement.width, placement.height), placement.rotation_deg)
    ).astype(np.int32)
    cv2.fillConvexPoly(mask, corners, 255)
    return mask


def placement_box(placement: Placement, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    height, width = shape
    corners = cv2.boxPoints(
        ((placement.center_x, placement.center_y), (placement.width, placement.height), placement.rotation_deg)
    )
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    return max(0, x0), max(0, y0), min(width, x1 + 1), min(height, y1 + 1)


def _square_crop(
    placement: Placement,
    shape: tuple[int, int],
    margin: float,
    minimum: int = 192,
) -> tuple[int, int, int, int]:
    height, width = shape
    side = max(placement.width, placement.height) * margin
    side = min(max(float(minimum), side), float(min(height, width)))
    half = side / 2.0
    center_x = float(np.clip(placement.center_x, half, width - half))
    center_y = float(np.clip(placement.center_y, half, height - half))
    return (
        round(center_x - half),
        round(center_y - half),
        round(center_x + half),
        round(center_y + half),
    )


def _hard_composite_inside_mask(
    source_bgr: np.ndarray,
    generated_bgr: np.ndarray,
    hard_mask: np.ndarray,
    feather_inside_px: float,
) -> np.ndarray:
    binary = (hard_mask > 0).astype(np.uint8)
    if feather_inside_px > 0:
        inside_distance = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        alpha = np.clip(inside_distance / feather_inside_px, 0.0, 1.0)
    else:
        alpha = binary.astype(np.float32)
    output = np.rint(
        generated_bgr.astype(np.float32) * alpha[..., None]
        + source_bgr.astype(np.float32) * (1.0 - alpha[..., None])
    ).astype(np.uint8)
    output[binary == 0] = source_bgr[binary == 0]
    if not np.array_equal(output[binary == 0], source_bgr[binary == 0]):
        raise AssertionError("Anchor hard-composite changed pixels outside the placement mask")
    return output


def composite_anchor(
    source_bgr: np.ndarray,
    asset_path: Path,
    placement: Placement,
    composition_config: CompositionConfig,
) -> AnchorResult:
    asset = load_asset(asset_path)
    edited, masks, metrics = composite_frame(source_bgr, asset, placement, composition_config)
    return AnchorResult(
        edited_bgr=edited,
        placement_mask=masks["placement"],
        object_seed_mask=masks["object"],
        backend="composite",
        metadata={"metrics": metrics, "asset": str(asset_path)},
    )


class AnchorQualityError(RuntimeError):
    """Raised when model inference completes but produces an unusable anchor."""


def _validate_generated_anchor(
    source_bgr: np.ndarray,
    generated_bgr: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    active = mask > 0
    if not np.any(active):
        raise AnchorQualityError("Anchor placement mask is empty")
    source_pixels = source_bgr[active].astype(np.int16)
    generated_pixels = generated_bgr[active].astype(np.int16)
    dark_fraction = float(np.mean(np.max(generated_pixels, axis=1) < 12))
    changed_fraction = float(
        np.mean(np.max(np.abs(generated_pixels - source_pixels), axis=1) > 12)
    )
    if dark_fraction > 0.65:
        raise AnchorQualityError(
            f"Generated anchor collapsed to a dark patch ({dark_fraction:.1%} dark pixels)"
        )
    if changed_fraction < 0.01:
        raise AnchorQualityError(
            f"Generated anchor did not create a visible edit ({changed_fraction:.1%} changed)"
        )
    return {
        "dark_fraction_inside_placement": dark_fraction,
        "changed_fraction_inside_placement": changed_fraction,
    }


class InpaintAnchorEditor:
    """Reference-guided SD1.5 inpainting with standard noise initialization.

    The reference Colab replaced source-crop DDIM inversion after it repeatedly
    collapsed to dark blobs. This adapter follows that working initialization
    strategy and keeps the strict hard-composite background contract.
    """

    def __init__(self, config: AnchorEditingConfig, device: str = "cuda") -> None:
        try:
            import torch
            from diffusers import StableDiffusionInpaintPipeline
        except ImportError as exc:
            raise RuntimeError("Anchor inpainting requires torch and diffusers") from exc
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("ROCm/CUDA device is not available to PyTorch")
        self.torch = torch
        self.device = device
        self.config = config
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            config.model_id,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(device)
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()
        self.ip_adapter_loaded = False
        if config.use_ip_adapter:
            self.pipe.load_ip_adapter(
                config.ip_adapter_repo,
                subfolder="models",
                weight_name=config.ip_adapter_weight,
            )
            self.pipe.set_ip_adapter_scale(config.ip_adapter_scale)
            self.ip_adapter_loaded = True

    def edit(
        self,
        source_bgr: np.ndarray,
        placement: Placement,
        object_prompt: str,
        reference_bgr: np.ndarray,
    ) -> AnchorResult:
        from PIL import Image

        config = self.config
        full_mask = placement_mask(source_bgr.shape[:2], placement)
        crop = _square_crop(placement, source_bgr.shape[:2], config.crop_margin)
        x0, y0, x1, y1 = crop
        source_crop_bgr = source_bgr[y0:y1, x0:x1]
        mask_crop = full_mask[y0:y1, x0:x1]
        source_rgb = cv2.cvtColor(
            cv2.resize(source_crop_bgr, (config.crop_size, config.crop_size), interpolation=cv2.INTER_LANCZOS4),
            cv2.COLOR_BGR2RGB,
        )
        mask_small = cv2.resize(
            mask_crop, (config.crop_size, config.crop_size), interpolation=cv2.INTER_NEAREST
        )
        prompt = (
            object_prompt.strip().rstrip(".")
            + f", naturally resting on {config.support_description}, fully inside the masked "
            "region, viewed from the same camera angle as the scene, correct scale and "
            "perspective, contact points touching the surface, realistic contact shadow, "
            "matching scene lighting, one object"
        )
        negative = (
            "multiple objects, rectangular patch, frame, poster, floating, duplicate, "
            "deformed, blurry, text, watermark, black square, dark hole, changed background"
        )
        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative,
            "image": Image.fromarray(source_rgb),
            "mask_image": Image.fromarray(mask_small),
            "height": config.crop_size,
            "width": config.crop_size,
            "num_inference_steps": config.inference_steps,
            "guidance_scale": config.guidance_scale,
            "generator": self.torch.Generator(device=self.device).manual_seed(config.seed),
        }
        if self.ip_adapter_loaded:
            reference_rgb = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)
            call_kwargs["ip_adapter_image"] = Image.fromarray(reference_rgb)
        with self.torch.inference_mode():
            generated_rgb = np.asarray(
                self.pipe(**call_kwargs).images[0].convert("RGB")
            ).copy()

        generated_bgr = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2BGR)
        generated_bgr = cv2.resize(
            generated_bgr, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LANCZOS4
        )
        generated_full = source_bgr.copy()
        generated_full[y0:y1, x0:x1] = generated_bgr
        edited = _hard_composite_inside_mask(
            source_bgr, generated_full, full_mask, config.feather_inside_px
        )
        quality = _validate_generated_anchor(source_bgr, edited, full_mask)
        return AnchorResult(
            edited_bgr=edited,
            placement_mask=full_mask,
            object_seed_mask=None,
            backend="sd15_inpaint",
            metadata={
                "config": asdict(config),
                "crop_xyxy": list(crop),
                "prompt": prompt,
                "initialization": "standard_inpainting_noise",
                "ip_adapter": self.ip_adapter_loaded,
                "quality": quality,
            },
        )

    def close(self) -> None:
        del self.pipe
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def edit_anchor(
    source_bgr: np.ndarray,
    reference_asset: Path,
    placement: Placement,
    object_prompt: str,
    composition_config: CompositionConfig,
    config: AnchorEditingConfig | None = None,
    device: str = "cuda",
) -> AnchorResult:
    config = config or AnchorEditingConfig()
    mode = config.mode
    if mode == "auto":
        mode = "inpaint" if device == "cuda" else "composite"
    if mode == "composite":
        return composite_anchor(source_bgr, reference_asset, placement, composition_config)
    if mode == "ddim_inpaint":
        mode = "inpaint"
    if mode != "inpaint":
        raise ValueError("Anchor mode must be auto, composite, or inpaint")

    reference = cv2.imread(str(reference_asset), cv2.IMREAD_UNCHANGED)
    if reference is None:
        raise FileNotFoundError(f"Could not decode reference asset: {reference_asset}")
    if reference.ndim == 3 and reference.shape[2] == 4:
        alpha = reference[:, :, 3].astype(np.float32) / 255.0
        white = np.full(reference.shape[:2] + (3,), 255, dtype=np.float32)
        reference_bgr = np.rint(
            reference[:, :, :3].astype(np.float32) * alpha[..., None]
            + white * (1.0 - alpha[..., None])
        ).astype(np.uint8)
    else:
        reference_bgr = reference[:, :, :3]

    editor = InpaintAnchorEditor(config, device)
    try:
        try:
            return editor.edit(source_bgr, placement, object_prompt, reference_bgr)
        except AnchorQualityError as exc:
            if not config.allow_composite_fallback:
                raise
            fallback = composite_anchor(
                source_bgr,
                reference_asset,
                placement,
                composition_config,
            )
            return AnchorResult(
                edited_bgr=fallback.edited_bgr,
                placement_mask=fallback.placement_mask,
                object_seed_mask=fallback.object_seed_mask,
                backend="composite_quality_fallback",
                metadata={
                    **fallback.metadata,
                    "rejected_backend": "sd15_inpaint",
                    "reason": str(exc),
                },
            )
    finally:
        editor.close()
