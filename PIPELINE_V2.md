# Pipeline V2: World-Space Video Insertion

This pipeline reads MapAnything camera/depth output and a fitted support plane,
places one GLB at a fixed world transform, renders it from every recovered
camera, tracks real foreground occluders with SAM2, resolves depth ordering,
and hard-composites a complete video.

## One-command validated run

`run_world_pipeline.py` combines the individually testable stages below. It
writes a manifest after every stage and validates frame counts, render depth,
semantic ordering, and zero background change before accepting an output.

```bash
source /workspace/rocm-venv/bin/activate
export HSA_OVERRIDE_GFX_VERSION=11.0.0

cd /workspace/video-insertion
python src/pipeline_v2/run_world_pipeline.py \
  --video /workspace/video-insertion/data/place_anything/sofa_original.mp4 \
  --reconstruction /workspace/mapanything-test/results/reconstruction.npz \
  --plane /workspace/mapanything-test/results/floor_plane.json \
  --asset /workspace/video-insertion/assets/3d/sofa.glb \
  --output-dir /workspace/mapanything-test/results/sofa_automated \
  --foreground-box 0.46 0.20 0.67 0.995 \
  --anchor-u 0.36 \
  --anchor-v 0.78 \
  --object-width 1.6 \
  --yaw-offset-degrees 15 \
  --ground-offset -0.003 \
  --cycles-samples 24 \
  --resume
```

Repeat `--foreground-box` for every first-frame object that may occlude the
inserted object. SAM2 tracks them as separate objects and the compositor uses
their union. `--resume` reuses only outputs whose contracts still validate.
Use `--dry-run` to print the commands without starting model inference or a
long Blender render.

This command starts from trusted geometry. A manually supplied GLB is a
geometry/compositing ablation, not a valid end-to-end prompt-only evaluation.
It does **not** yet select a support surface from language or discover every
possible occluder without an initial box. Those are separate inference stages
and must not be conflated with rendering correctness.

For blind prompt-only runs, pass `--prompt` instead of `--asset`. The runner
uses the open-source Shap-E text-conditioned model to generate a GLB under
`generated_asset/`, then sends that generated asset through the same geometry,
rendering, and compositing stages. The generated prompt, seed, backend, and mesh
statistics are recorded. Shap-E mesh quality and ROCm behavior must be validated
on the AMD instance before treating it as the final asset generator.

## Render

```bash
cd /workspace/video-insertion

blender -b \
  --python src/pipeline_v2/render_blender.py \
  -- \
  --reconstruction /workspace/mapanything-test/results/reconstruction.npz \
  --plane /workspace/mapanything-test/results/floor_plane.json \
  --asset /workspace/video-insertion/assets/3d/sofa.glb \
  --output-dir /workspace/mapanything-test/results/sofa_render \
  --anchor-u 0.30 \
  --anchor-v 0.84 \
  --object-width 2.0 \
  --yaw-offset-degrees 15
```

The renderer writes transparent PNGs, OpenEXR depth passes, and a manifest.

## Preview

```bash
source /workspace/rocm-venv/bin/activate
cd /workspace/video-insertion

python src/pipeline_v2/make_render_preview.py \
  --reconstruction /workspace/mapanything-test/results/reconstruction.npz \
  --render-dir /workspace/mapanything-test/results/sofa_render \
  --output-dir /workspace/mapanything-test/results/sofa_preview
```

Review `sofa_preview/render_contact_sheet.jpg` before implementing depth-aware
visibility. At this stage the person is expected to remain behind the render;
that is intentional and prevents geometry and occlusion failures from being
mixed together.

## Depth-aware visibility

Once the world-space render is stable, compare Blender's object Z pass against
MapAnything scene depth. MapAnything stores camera-Z depth, so the compositor
converts it to distance along each camera ray before comparison.

```bash
export OPENCV_IO_ENABLE_OPENEXR=1

python src/pipeline_v2/depth_composite.py \
  --reconstruction /workspace/mapanything-test/results/reconstruction.npz \
  --render-dir /workspace/mapanything-test/results/sofa_render_v2 \
  --output-dir /workspace/mapanything-test/results/sofa_depth_composite
```

Open `sofa_depth_composite/depth_composite_contact_sheet.jpg`. Red pixels in
the debug visibility images are source geometry that is clearly in front of
the sofa. Yellow pixels have invalid or rejected scene depth and preserve the
original frame by default. The compositor also asserts that pixels outside the
final visible object alpha are unchanged.

This depth stage resolves static geometry and coarse person ordering. SAM2
foreground tracking is a separate refinement for uncertain moving-object
boundaries; it must run on the original video, not on the inserted-object
render.

## SAM2 foreground occlusion

Raw reconstructed depth must not cut holes through the render. Track the real
foreground object through every consecutive source frame, then use depth only
to order that coherent semantic mask against the rendered object.

```bash
python src/pipeline_v2/track_sam2_foreground.py \
  --video /workspace/video-insertion/data/place_anything/sofa_original.mp4 \
  --reconstruction /workspace/mapanything-test/results/reconstruction.npz \
  --output-dir /workspace/mapanything-test/results/person_tracking \
  --box-normalized 0.46 0.20 0.67 0.995

export OPENCV_IO_ENABLE_OPENEXR=1

python src/pipeline_v2/semantic_composite.py \
  --reconstruction /workspace/mapanything-test/results/reconstruction.npz \
  --render-dir /workspace/mapanything-test/results/sofa_render_v2 \
  --foreground-mask-dir /workspace/mapanything-test/results/person_tracking/selected_masks \
  --output-dir /workspace/mapanything-test/results/sofa_semantic_composite
```

Review `person_tracking/anchor_preview.jpg` before trusting propagation. The
green overlay must contain the complete person and no large background region.
The semantic compositor never applies raw depth outside the tracked mask.

## Full-video preview

Expand the ten validated MapAnything cameras over the complete source timeline.
The default uses cubic Hermite camera-center interpolation and quaternion SQUAD
so both linear and angular velocity remain continuous at sparse keyframes.
`--pose-interpolation linear` remains available for diagnostics.
Intrinsics are scaled from reconstruction resolution to source-video resolution,
then a robust median calibration is used to prevent focal-length breathing.

```bash
python src/pipeline_v2/prepare_full_timeline.py \
  --reconstruction /workspace/mapanything-test/results/reconstruction.npz \
  --video /workspace/video-insertion/data/place_anything/sofa_original.mp4 \
  --output /workspace/mapanything-test/results/full_timeline.npz \
  --pose-interpolation smooth
```

Render every source frame at full resolution. Depth EXRs are intentionally
disabled because semantic ordering was already validated on the keyframes.

```bash
blender -b \
  --python src/pipeline_v2/render_blender.py \
  -- \
  --reconstruction /workspace/mapanything-test/results/full_timeline.npz \
  --plane /workspace/mapanything-test/results/floor_plane.json \
  --asset /workspace/video-insertion/assets/3d/sofa.glb \
  --output-dir /workspace/mapanything-test/results/sofa_full_render \
  --anchor-u 0.36 \
  --anchor-v 0.78 \
  --object-width 1.6 \
  --yaw-offset-degrees 15 \
  --ground-offset -0.003 \
  --shadow-catcher \
  --cycles-samples 24 \
  --no-depth
```

`--shadow-catcher` switches the color render to Cycles and adds a transparent
floor receiver. The resulting RGBA includes the sofa and its contact shadow,
so the existing hard compositor preserves the original scene everywhere else.
The small negative ground offset hides sub-pixel gaps at the feet without
changing the reconstructed world-space trajectory.

Compose the original frames, full-resolution renders, and full-resolution SAM2
masks. The ten semantic depth decisions are assigned to their nearest timeline
frames; in the current example all validated overlaps place the person in front.

```bash
python src/pipeline_v2/compose_full_video.py \
  --video /workspace/video-insertion/data/place_anything/sofa_original.mp4 \
  --timeline /workspace/mapanything-test/results/full_timeline.npz \
  --render-dir /workspace/mapanything-test/results/sofa_full_render \
  --foreground-mask-dir /workspace/mapanything-test/results/person_tracking/full_masks \
  --keyframe-ordering /workspace/mapanything-test/results/sofa_semantic_composite/semantic_composite_manifest.json \
  --output /workspace/mapanything-test/results/sofa_full_preview.mp4
```

Inspect `sofa_full_preview_contact_sheet.jpg` and the MP4 for world-space drift,
mask flicker, foot/floor intersection, and changes in apparent sofa scale. This
preview determines whether sparse-camera interpolation is sufficient or a full
per-frame reconstruction is required.
