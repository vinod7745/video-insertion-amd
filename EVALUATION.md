# Evaluation Plan

## InsertAnywhere reference cases

- Project page: https://myyzzzoooo.github.io/InsertAnywhere/
- Paper: https://arxiv.org/abs/2512.17504
- Candidate qualitative scenarios: rabbit plush on a bed, coffee machine on a
  kitchen table, drawer near a wall, and laptop on a table near a mirror.
- Compare world-space stability, foreground occlusion, floor or surface contact,
  lighting and shadow integration, object identity, and background preservation.
- Use published results only after inference for evaluator-side visual
  comparison. The inference process receives only the source clip and a short
  text prompt. It must not receive the published result, published reference
  image, or a manually selected 2D/3D asset.
- The requested object must be generated from the prompt. Supplying a matching
  GLB, such as the sofa used while validating world-space rendering, measures
  geometry/compositing only and is not an end-to-end prompt-to-video result.

The project page reports VOIBench results, but the benchmark and complete code
must be obtained from the authors before claiming a direct quantitative
comparison. Until then, label these cases as qualitative reference evaluations.

### Evaluation order

1. **Coffee Machine** - horizontal kitchen-table support; closest generalization
   test for the current support-plane renderer.
2. **Laptop** - table placement plus a mirror; intentionally tests reflections
   that the current shadow-catcher renderer does not synthesize.
3. **Drawer** - placement against a wall; requires automatic selection of a
   vertical support plane instead of assuming the floor.
4. **Rabbit Plush** - placement on a bed; requires non-planar or deformable
   support handling and should be treated as an expected current limitation.

The project page directly hosts reference PNGs and combined Source/Pika/Kling/
Ours comparison MP4s. Dataset preparation may crop the Source panel, but it must
delete the combined comparison file before creating the inference bundle. A
source panel extracted this way is a recompressed derivative, not a clean
benchmark input. Preserve this distinction in reports and prefer original
VOIBench clips when the authors publish them or grant access.

### Blind inference contract

Allowed inputs:

1. Source video.
2. Short insertion prompt containing object and placement language.

Forbidden inputs:

1. Published output video or frames.
2. Published reference-object image.
3. Hand-selected object cutout or GLB matching the requested object.
4. Evaluator annotations derived from the published output.

The current world renderer satisfies camera geometry, grounding, shadows, and
occlusion once a GLB exists. End-to-end evaluation additionally requires a
generated-asset stage: prompt to generated isolated reference, then generated
reference to textured 3D asset. Until that stage is connected, world-renderer
results must be labeled as geometry-only ablations.
