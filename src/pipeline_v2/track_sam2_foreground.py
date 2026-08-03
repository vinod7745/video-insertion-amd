"""Track a real foreground object through the original video with SAM2."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--box-normalized",
        type=float,
        nargs=4,
        action="append",
        metavar=("X0", "Y0", "X1", "Y1"),
        required=True,
        help=(
            "Normalized first-frame box. Repeat the option to track multiple "
            "foreground objects; their masks are unioned for compositing."
        ),
    )
    parser.add_argument("--model-id", default="facebook/sam2.1-hiera-tiny")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    return parser.parse_args()


def decode_video(video_path: Path) -> tuple[list[np.ndarray], float]:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return frames, fps


def initial_mask(
    frame_bgr: np.ndarray,
    normalized_box: list[float],
    model_id: str,
    device: str,
) -> tuple[np.ndarray, float, list[float]]:
    import cv2

    from sam2.sam2_image_predictor import SAM2ImagePredictor

    height, width = frame_bgr.shape[:2]
    box = np.asarray(
        [
            normalized_box[0] * width,
            normalized_box[1] * height,
            normalized_box[2] * width,
            normalized_box[3] * height,
        ],
        dtype=np.float32,
    )
    if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise ValueError("Normalized box must describe a valid region inside the frame")

    predictor = SAM2ImagePredictor.from_pretrained(model_id)
    if hasattr(predictor, "model"):
        predictor.model.to(device)
    predictor.set_image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    best = int(np.argmax(scores))
    mask = masks[best].astype(bool)
    if int(mask.sum()) < 100:
        raise RuntimeError("SAM2 produced an implausibly small initial foreground mask")
    return mask, float(scores[best]), box.tolist()


def reconstruction_selection(
    reconstruction_path: Path,
) -> tuple[list[int], tuple[int, int]]:
    reconstruction = np.load(reconstruction_path)
    if "frame_paths" not in reconstruction.files:
        raise RuntimeError("Reconstruction does not contain frame_paths")
    depth_key = "depths" if "depths" in reconstruction.files else "depth_z"
    if depth_key not in reconstruction.files:
        raise RuntimeError("Reconstruction does not contain depths or depth_z")
    indices: list[int] = []
    for position, raw_path in enumerate(reconstruction["frame_paths"]):
        match = re.search(r"_(\d+)$", Path(str(raw_path)).stem)
        indices.append(int(match.group(1)) if match else position)
    depth_shape = np.asarray(reconstruction[depth_key]).squeeze().shape
    if len(depth_shape) != 3:
        raise RuntimeError(f"Unexpected reconstruction depth shape: {depth_shape}")
    return indices, (int(depth_shape[1]), int(depth_shape[2]))


def make_preview(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    preview = frame.copy()
    selected = mask.astype(bool)
    preview[selected] = (
        0.35 * preview[selected] + 0.65 * np.array([0, 255, 0])
    ).astype(np.uint8)
    return preview


def union_logit_masks(mask_logits: object) -> tuple[np.ndarray, float]:
    """Return a union mask and mean positive logit for all tracked objects."""
    logits = mask_logits.detach().float().cpu().numpy()
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits[:, 0]
    elif logits.ndim == 2:
        logits = logits[None]
    if logits.ndim != 3:
        raise RuntimeError(f"Unexpected SAM2 video logits shape: {logits.shape}")
    union = np.any(logits > 0, axis=0)
    positive = logits[logits > 0]
    score = float(positive.mean()) if positive.size else -20.0
    return union, score


def main() -> None:
    import cv2

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    full_mask_dir = args.output_dir / "full_masks"
    selected_mask_dir = args.output_dir / "selected_masks"
    preview_dir = args.output_dir / "selected_previews"
    for directory in (full_mask_dir, selected_mask_dir, preview_dir):
        directory.mkdir(exist_ok=True)

    frames, fps = decode_video(args.video)
    anchor_masks: list[np.ndarray] = []
    anchor_scores: list[float] = []
    boxes: list[list[float]] = []
    for normalized_box in args.box_normalized:
        mask, score, box = initial_mask(
            frames[0], list(normalized_box), args.model_id, args.device
        )
        anchor_masks.append(mask)
        anchor_scores.append(score)
        boxes.append(box)
    anchor_mask = np.any(np.stack(anchor_masks), axis=0)
    cv2.imwrite(str(args.output_dir / "anchor_mask.png"), anchor_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(args.output_dir / "anchor_preview.jpg"), make_preview(frames[0], anchor_mask))

    from sam2.sam2_video_predictor import SAM2VideoPredictor

    predictor = SAM2VideoPredictor.from_pretrained(args.model_id).to(args.device)
    tracked: dict[int, np.ndarray] = {}
    records: list[dict[str, float | int]] = []
    with tempfile.TemporaryDirectory(prefix="sam2-original-video-") as directory:
        frame_dir = Path(directory)
        for index, frame in enumerate(frames):
            path = frame_dir / f"{index:05d}.jpg"
            cv2.imwrite(
                str(path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality],
            )
        state = predictor.init_state(video_path=str(frame_dir))
        for object_index, mask in enumerate(anchor_masks, start=1):
            predictor.add_new_mask(
                state, frame_idx=0, obj_id=object_index, mask=mask
            )
        previous_area = int(anchor_mask.sum())
        for frame_index, _, mask_logits in predictor.propagate_in_video(state):
            index = int(frame_index)
            if index >= len(frames):
                break
            mask, mean_positive_logit = union_logit_masks(mask_logits)
            if mask.shape != frames[index].shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (frames[index].shape[1], frames[index].shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            area = int(mask.sum())
            area_ratio = area / max(previous_area, 1)
            tracked[index] = mask
            records.append(
                {
                    "frame": index,
                    "area": area,
                    "area_ratio_to_previous": float(area_ratio),
                    "mean_positive_logit": mean_positive_logit,
                }
            )
            if area > 0:
                previous_area = area

    if len(tracked) != len(frames):
        missing = sorted(set(range(len(frames))) - set(tracked))
        raise RuntimeError(f"SAM2 did not return all video frames; missing {missing[:10]}")

    for index, mask in tracked.items():
        cv2.imwrite(str(full_mask_dir / f"{index:05d}.png"), mask.astype(np.uint8) * 255)

    selected_indices, (target_height, target_width) = reconstruction_selection(
        args.reconstruction
    )
    for reconstruction_index, source_index in enumerate(selected_indices):
        if source_index not in tracked:
            raise RuntimeError(f"Selected source frame {source_index} is outside the video")
        frame = frames[source_index]
        mask = tracked[source_index]
        resized_mask = cv2.resize(
            mask.astype(np.uint8) * 255,
            (target_width, target_height),
            interpolation=cv2.INTER_NEAREST,
        )
        resized_frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(selected_mask_dir / f"frame_{reconstruction_index:02d}.png"), resized_mask)
        cv2.imwrite(
            str(preview_dir / f"frame_{reconstruction_index:02d}.jpg"),
            make_preview(resized_frame, resized_mask > 0),
        )

    metadata = {
        "backend": "sam2",
        "model_id": args.model_id,
        "video": str(args.video),
        "fps": fps,
        "frame_count": len(frames),
        "object_count": len(anchor_masks),
        "anchor_boxes_pixels": boxes,
        "anchor_scores": anchor_scores,
        "selected_source_indices": selected_indices,
        "records": records,
    }
    metadata_path = args.output_dir / "tracking_manifest.json"
    with metadata_path.open("w") as file:
        json.dump(metadata, file, indent=2)
    print(f"Tracked frames: {len(frames)}")
    print(f"Anchor preview: {args.output_dir / 'anchor_preview.jpg'}")
    print(f"Selected masks: {selected_mask_dir}")
    print(f"Manifest: {metadata_path}")


if __name__ == "__main__":
    main()
