# Implemented architecture

## Scope

The reliable MVP inserts one object into one continuous video shot. Placement
is explicit, motion is supplied or tracked, and depth ordering is represented
by foreground masks. Models are optional adapters around a deterministic core.

Existing insertion benchmarks provide reference objects, trajectories, or
paired backgrounds, but none is a mature, readily downloadable match for this
project's text-generated reference, explicit trajectory, and
background-preservation contract.

## Pipeline

1. **Placement**
   - `static`: locked camera only.
   - `keyframes`: interpolate an explicit trajectory.
   - `track_surface`: LK optical flow plus an absolute RANSAC homography.
   - `host_relative`: follow a segmented host, such as a train, while
     preserving the requested frame-zero offset and relative scale.

2. **Reference**
   - Preferred reliable input: transparent RGBA image.
   - Optional: SDXL-Turbo generates chroma-background candidates, followed by
     deterministic chroma matting and candidate validation.

3. **Anchor**
   - Reliable mode: deterministic reference composite.
   - Optional mode: SD1.5 inpainting with IP-Adapter identity conditioning and
     standard inpainting-noise initialization.
   - A collapse gate rejects dark or unchanged anchors and records a
     deterministic reference-composite fallback unless strict-anchor mode is
     enabled.
   - Composite mode supports bottom-contact alignment for upright supplied
     assets, but it does not infer a new viewpoint.
   - The output is hard-restored outside the placement mask.

4. **Object segmentation and propagation**
   - Exact transformed alpha is authoritative for deterministic anchors.
   - Diffusion anchors use SAM2 image segmentation when available, with a
     frame-difference fallback.
   - The segmented anchor's frame-zero offset and dimensions are preserved in
     a render trajectory; the original trajectory remains the write budget.
   - The anchor appearance follows the explicit trajectory.
   - SAM2 optionally propagates/refines the edited-object mask. Confidence is
     checked against the geometric expectation. On a drop, Grounding DINO plus
     SAM2 is attempted; if unavailable or rejected, the geometric mask is used
     and the fallback is recorded.

5. **Occlusion and composition**
   - A white source-foreground mask keeps the original scene in front.
   - The compositor writes only inside the placement mask.
   - Shadow and boundary effects are clipped to the same write budget.
   - Source pixels outside placement are restored byte-for-byte before
     encoding.

## Mask contract

Every mask is source-resolution `uint8`; `255` means active.

| Mask | Meaning |
|---|---|
| Placement | Complete permitted write region |
| Object | Visible object after propagation and occlusion |
| Boundary ring | `dilate(object) - object`, clipped to placement |
| Evaluation background | Exact inverse of placement |

Back-L1 on the evaluation background is an assertion and must be exactly zero
before lossy encoding. It is not a competitive quality metric. The meaningful
seam diagnostic is the boundary-region Lab gradient gap.

## Model boundary

SAM2, Grounding DINO, SDXL-Turbo, and diffusion inpainting load lazily. Missing
optional models do not prevent a supplied-RGBA, explicit-trajectory run. Every
fallback is recorded in `pipeline_manifest.json` or `propagation.json`.

The reliable core does not implement custom dual-anchor UNet attention,
per-frame diffusion regeneration, automatic monocular depth ordering, or prompt
tuning. These are research extensions and are not claimed by this MVP.

A 2D RGBA reference cannot reveal unseen sides of a volumetric object. For a
front-view reference inserted into a three-quarter-view scene, inpainting or a
separate view-synthesis/3D stage is required before propagation. SAM2 solves
mask propagation, not viewpoint, contact geometry, or depth ordering.

## Acceptance checks

- Trajectory length equals rendered frame count.
- Placement, object, boundary, and evaluation masks exist for every frame.
- Object and boundary masks are contained by placement.
- Full occlusion restores source pixels exactly.
- At least 5% of each frame remains evaluable background.
- Pre-encoding Back-L1 is exactly `0.0`.
- Input resolution and FPS are preserved.
- Boundary quality and temporal mask stability are reported separately.
