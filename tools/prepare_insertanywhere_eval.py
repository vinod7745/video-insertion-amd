"""Prepare blind prompt-only fixtures from InsertAnywhere comparison media."""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np


BASE_URL = "https://myyzzzoooo.github.io/InsertAnywhere"
CASES = {
    "coffee_machine": {
        "video": "projectpage_coffee_machine.mp4",
        "layout": "vertical",
        "prompt": "Black coffee machine on the right countertop.",
    },
    "laptop": {
        "video": "projectpage_laptop.mp4",
        "layout": "vertical",
        "prompt": "Open black laptop on the vanity table.",
        "output_resolution": [640, 360],
        "postprocess": "De-anamorphosed published Source panel to 640x360.",
    },
    "drawer": {
        "video": "projectpage_drawer.mp4",
        "layout": "vertical",
        "prompt": "Wooden drawer cabinet against the left wall.",
    },
    "rabbit_plush": {
        "video": "projectpage_rabbit_doll.mp4",
        "layout": "vertical",
        "prompt": "Pink rabbit plush on the bed.",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, output.open("wb") as file:
        shutil.copyfileobj(response, file)


def source_crop(frame: np.ndarray, layout: str) -> np.ndarray:
    height, width = frame.shape[:2]
    if layout == "vertical":
        if height % 4:
            raise RuntimeError(f"Expected four equal vertical panels, got {width}x{height}")
        return frame[: height // 4]
    if layout == "horizontal":
        if width % 4:
            raise RuntimeError(f"Expected four equal horizontal panels, got {width}x{height}")
        return frame[:, : width // 4]
    raise ValueError(layout)


def extract_source_video(
    input_path: Path,
    output_path: Path,
    layout: str,
    output_resolution: list[int] | None = None,
) -> dict:
    capture = cv2.VideoCapture(str(input_path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    ok, first = capture.read()
    if not ok or frame_count <= 0 or fps <= 0:
        capture.release()
        raise RuntimeError(f"Could not decode {input_path}")
    cropped = source_crop(first, layout)
    source_panel_resolution = [cropped.shape[1], cropped.shape[0]]
    if output_resolution is not None:
        cropped = cv2.resize(
            cropped, tuple(output_resolution), interpolation=cv2.INTER_CUBIC
        )
    height, width = cropped.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create {output_path}")
    samples = {0: cropped.copy()}
    writer.write(cropped)
    written = 1
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        crop = source_crop(frame, layout)
        if output_resolution is not None:
            crop = cv2.resize(
                crop, tuple(output_resolution), interpolation=cv2.INTER_CUBIC
            )
        if crop.shape[:2] != (height, width):
            writer.release()
            capture.release()
            raise RuntimeError("Source panel dimensions changed during the video")
        writer.write(crop)
        if written in {frame_count // 2, frame_count - 1}:
            samples[written] = crop.copy()
        written += 1
    capture.release()
    writer.release()
    if written != frame_count:
        raise RuntimeError(f"Expected {frame_count} frames, wrote {written}")

    preview_width = 480
    tiles = []
    for index in (0, frame_count // 2, frame_count - 1):
        frame = samples[index]
        scale = preview_width / frame.shape[1]
        tile = cv2.resize(
            frame,
            (preview_width, round(frame.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
        cv2.putText(
            tile,
            f"Source frame {index}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        tiles.append(tile)
    verification = cv2.VideoCapture(str(output_path))
    verified_frames = int(verification.get(cv2.CAP_PROP_FRAME_COUNT))
    verified_width = int(verification.get(cv2.CAP_PROP_FRAME_WIDTH))
    verified_height = int(verification.get(cv2.CAP_PROP_FRAME_HEIGHT))
    verification.release()
    if (verified_frames, verified_width, verified_height) != (
        frame_count,
        width,
        height,
    ):
        raise RuntimeError("Encoded source video failed frame or resolution validation")

    return {
        "frame_count": frame_count,
        "fps": fps,
        "duration_seconds": frame_count / fps,
        "resolution": [width, height],
        "published_source_panel_resolution": source_panel_resolution,
        "preview": np.hstack(tiles),
    }


def main() -> None:
    args = parse_args()
    comparison_dir = args.output_dir / "comparisons"
    source_dir = args.output_dir / "source_videos"
    source_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "type": "blind_prompt_only_evaluation",
        "inference_contract": ["source_video", "prompt"],
        "forbidden_inference_inputs": [
            "published_result_video",
            "published_reference_image",
            "manually_selected_2d_asset",
            "manually_selected_3d_asset",
        ],
        "warning": (
            "Source panels are cropped from recompressed comparison videos; "
            "they are not clean VOIBench benchmark files."
        ),
        "cases": {},
    }
    for name, case in CASES.items():
        comparison = comparison_dir / case["video"]
        source = source_dir / f"{name}_source.mp4"
        download(f"{BASE_URL}/static/videos/{case['video']}", comparison)
        extract_source_video(
            comparison,
            source,
            case["layout"],
            case.get("output_resolution"),
        )
        manifest["cases"][name] = {
            "source_video": str(source.relative_to(args.output_dir)),
            "prompt": case["prompt"],
        }
        print(f"Prepared {name}: {source}")

    # Comparison files contain competing outputs and must never survive into the
    # inference bundle.
    shutil.rmtree(comparison_dir)
    with (args.output_dir / "cases.json").open("w") as file:
        json.dump(manifest, file, indent=2)
    (args.output_dir / "README.md").write_text(
        "# Blind prompt-only evaluation fixtures\n\n"
        "The inference process may read only each source video and its short text "
        "prompt from `cases.json`. This bundle deliberately excludes published "
        "results, reference-object images, and preselected 2D or 3D assets. The "
        "pipeline must generate the requested object itself.\n\n"
        "These source clips were cropped from recompressed comparison media and are "
        "suitable for internal qualitative smoke tests, not direct VOIBench scoring.\n"
    )
    print(f"Manifest: {args.output_dir / 'cases.json'}")


if __name__ == "__main__":
    main()
