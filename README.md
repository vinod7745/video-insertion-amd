# Anchor-first video object insertion

This repository contains one coherent MVP with a strict boundary between the
reliable compositor and optional GPU models.

```text
object prompt or RGBA reference
        -> clean reference
explicit placement / host motion
        -> one edited anchor frame
        -> authoritative anchor object mask
        -> trajectory propagation and optional SAM2 mask refinement
        -> source-foreground occlusion
        -> four-mask hard composite
        -> Back-L1 assertion, boundary diagnostics, final video
```

## What each component does

| Stage | Required implementation | Optional model adapter |
|---|---|---|
| Reference | supplied transparent PNG or chroma matting | SDXL-Turbo text-to-image |
| Placement | static, keyframes, LK homography, or host masks | none |
| Anchor | deterministic RGBA composite | SD1.5 inpainting and IP-Adapter |
| Object mask | exact transformed alpha or frame difference | SAM2 image segmentation |
| Propagation | anchor appearance warped along explicit poses | SAM2 mask refinement |
| Recovery | geometric mask fallback | Grounding DINO + SAM2 when confidence drops |
| Occlusion | supplied foreground masks | externally generated SAM2 masks |
| Composition | four masks and hard background assertion | none |

SAM2 refines masks; it does not decide the trajectory. Grounding DINO proposes
a recovery region; it does not decide depth. The object prompt must describe
one object only. Placement, motion, and occlusion are separate inputs.

The reliable core does not claim custom dual-anchor UNet attention or per-frame
diffusion regeneration. Those were removed from the default path because the
reviewed notebook consumed about 1.85 GB for an attention bank and produced
rectangular reference-background artifacts.

For camera-aware 3D insertion, see [PIPELINE_V2.md](PIPELINE_V2.md). Its
`run_world_pipeline.py` entry point automates the validated MapAnything,
Blender, SAM2, semantic depth-ordering, and hard-compositing stages once a
reconstruction and support plane are available. For blind inference, pass a
text `--prompt`; Shap-E generates the GLB inside the run directory. Passing an
existing `--asset` is retained only for geometry/compositing ablations.

## Radeon Cloud setup

The existing ROCm PyTorch installation must remain untouched:

```bash
cd /workspace/video-insertion
source /workspace/rocm-venv/bin/activate
python -m pip install -r requirements.txt
python src/check_environment.py
```

`requirements.txt` intentionally excludes `torch`. On ROCm, PyTorch still uses
the device string `cuda`.

For SDXL/inpainting anchor adapters, install only the model-layer packages if they are
not already present:

```bash
python -m pip install -r requirements-models.txt
python src/check_environment.py --require-models
```

For SAM2 on Radeon, disable its optional CUDA extension before installing the
repository revision you have tested:

```bash
export SAM2_BUILD_CUDA=0
python -m pip install "git+https://github.com/facebookresearch/sam2.git"
```

The pipeline records `sam2`, `geometry`, or `geometry_fallback` in
`propagation.json`; it never reports that SAM2 ran when it did not.

## Run the reference Colab tabletop example

Generate the same 24-frame tabletop camera-pan input and placement trajectory
used by `text_guided_video_object_insertion_colab.ipynb`:

```bash
python src/tabletop_demo_data.py --output-dir demo_tabletop
```

On the Radeon Cloud GPU, generate the mug with SDXL-Turbo, edit the anchor with
SD1.5 inpainting, and refine its propagated masks with SAM2 when available:

```bash
python src/run_pipeline.py \
  --input demo_tabletop/tabletop_input.mp4 \
  --prompt "a red ceramic coffee mug" \
  --output-dir outputs/tabletop_model \
  --mode keyframes \
  --keyframes demo_tabletop/trajectory.json \
  --anchor-mode inpaint \
  --anchor-segmentation auto \
  --mask-propagation auto \
  --anchor-steps 20 \
  --max-frames 24 \
  --no-audio
```

The notebook's longer prompt also asks for a painting on the wall. That second
edit is intentionally excluded because it lies outside the single tabletop
placement mask and violates the one-object insertion contract.

## External Place Anything sofa fixture

`data/place_anything/sofa_original.mp4` is the original room clip published on
the [Place Anything project page](https://place-anything.github.io/). Earlier
geometry diagnostics used the published result to study placement, but that is
not a valid blind inference path and must not be used for benchmark runs.

```bash
python src/derive_pair_trajectory.py \
  --source data/place_anything/sofa_original.mp4 \
  --published-result data/place_anything/sofa_published_result.mp4 \
  --output data/place_anything/sofa_trajectory.json \
  --preview data/place_anything/sofa_trajectory_preview.jpg \
  --max-frames 60
```

The command above is retained only for evaluator-side historical analysis. Do
not place the published result or derived trajectory in a prompt-only inference
bundle. This is a stress test, not a reproduction claim. Place Anything uses 3D
generation, video reconstruction, and 3D insertion; this repository uses an
explicit 2D trajectory, an alpha-matted reference, and SAM2 mask propagation.
A front-view sofa composited directly into this clip will remain a flat
front-view cutout. Masking and SAM2 cannot synthesize the missing side view.

For the closest supported test, use the cleaned sofa only as IP-Adapter identity
guidance and require diffusion to create a scene-perspective anchor. Strict mode
stops the run instead of silently reverting to the invalid flat cutout:

```bash
python src/run_pipeline.py \
  --input data/place_anything/sofa_original.mp4 \
  --asset data/place_anything/sofa_rgba_clean.png \
  --prompt "a white leather two-seat sofa" \
  --output-dir outputs/place_anything_sofa_inpaint \
  --mode keyframes \
  --keyframes data/place_anything/sofa_trajectory.json \
  --asset-anchor bottom_center \
  --anchor-mode inpaint \
  --strict-anchor \
  --support-description "the light wood floor" \
  --anchor-segmentation sam2 \
  --mask-propagation sam2 \
  --anchor-steps 30 \
  --max-frames 12 \
  --no-audio
```

Inspect `anchor/edited.png` first. Continue to the video only when that image
has a plausible three-quarter view and visible floor contact. This remains a
2D-anchor approximation for modest camera motion, not 3D reconstruction.

## Run the included train/car demo

This fixture demonstrates the exact request “move the car beside the train” and
also makes the train occlude the top of the car:

```bash
python src/demo_data.py --output-dir demo

python src/run_pipeline.py \
  --input demo/input_train.mp4 \
  --asset demo/car_rgba.png \
  --prompt "a small red toy car" \
  --output-dir outputs/train_demo \
  --mode host_relative \
  --host-mask-dir demo/host_masks \
  --occluder-mask-dir demo/occluder_masks \
  --center 0.359 0.569 \
  --size 0.109 0.117 \
  --anchor-mode composite \
  --mask-propagation geometry \
  --no-audio
```

`host_relative` reads the train mask in every frame, keeps the frame-zero
car-to-train offset, and scales the car with the host mask. Supplying the same
train masks as `--occluder-mask-dir` places the train in front wherever the two
masks overlap.

## Run on a real video

Start with a transparent reference and an explicit keyframed trajectory:

```bash
python src/run_pipeline.py \
  --input data/raw/input.mp4 \
  --asset assets/car_topdown.png \
  --prompt "a small red vintage toy car" \
  --output-dir outputs/real_video \
  --mode keyframes \
  --keyframes trajectory.example.json \
  --anchor-mode composite \
  --mask-propagation auto
```

After placement and occlusion are correct, test the optional diffusion anchor:

```bash
python src/run_pipeline.py \
  --input data/raw/input.mp4 \
  --asset assets/car_topdown.png \
  --prompt "a small red vintage toy car" \
  --output-dir outputs/inpaint_anchor \
  --mode keyframes \
  --keyframes trajectory.example.json \
  --anchor-mode inpaint \
  --anchor-segmentation auto \
  --mask-propagation auto
```

The inpainting mode uses standard noise initialization because source-crop DDIM
inversion collapsed to dark patches on this example. A quality gate rejects a
dark or unchanged anchor and records a clean-reference composite fallback. Stop
and inspect `anchor/edited.png` before trusting the propagated video.

Use `--strict-anchor` for perspective-critical objects. It disables that
composite fallback because a successful 2D fallback can still be geometrically
wrong. The renderer preserves the accepted anchor object's actual location and
size in `render_trajectory.json`, while `trajectory_resolved.json` remains the
larger permitted write region.

## Outputs

```text
outputs/<run>/
  reference/
    selected_reference.png
  anchor/
    source.png
    edited.png
    placement_mask.png
    object_mask.png
    object_rgba.png
    anchor.json
  rough/
    rough.mp4
    masks/object/
  propagated_object_masks/
    00000.png ...
    propagation.json
  masks/
    placement/
    object/
    boundary_ring/
    evaluation_background/
  trajectory_resolved.json
  render_trajectory.json
  final.mp4
  debug_overlay.mp4
  composition_report.json
  evaluation.json
  pipeline_manifest.json
```

Mask convention is `uint8`, where `255` means active:

- `placement`: the complete region the pipeline is permitted to modify.
- `object`: the visible object after propagated-mask and occlusion constraints.
- `boundary_ring`: `dilate(object) - object`, clipped to placement.
- `evaluation_background`: exactly the inverse placement mask.

Before encoding every frame, pixels in `evaluation_background` are asserted
byte-identical to the source. Back-L1 is therefore an invariant with value zero,
not a competitive quality score. Boundary quality is evaluated separately.

## Verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests cover mask algebra, hard background preservation, occlusion,
keyframes, host-relative motion, anchor extraction, confidence rejection, and a
weight-free eight-frame end-to-end pipeline.
