"""Render a GLB from reconstructed MapAnything cameras using Blender.

Run with Blender, not the regular Python interpreter:

    blender -b --python render_blender.py -- [arguments]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import (  # noqa: E402
    blender_camera_parameters,
    intersect_pixel_with_plane,
    opencv_camera_to_blender,
)


def parse_args() -> argparse.Namespace:
    arguments = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--plane", type=Path, required=True)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--anchor-u", type=float, default=0.30)
    parser.add_argument("--anchor-v", type=float, default=0.84)
    parser.add_argument("--object-width", type=float, default=2.0)
    parser.add_argument("--yaw-offset-degrees", type=float, default=15.0)
    parser.add_argument(
        "--ground-offset",
        type=float,
        default=-0.003,
        help="World-space offset along the floor normal; negative values sink the asset.",
    )
    parser.add_argument(
        "--shadow-catcher",
        action="store_true",
        help="Use Cycles and a transparent floor receiver for contact shadows.",
    )
    parser.add_argument(
        "--cycles-samples",
        type=int,
        default=24,
        help="Cycles samples used when --shadow-catcher is enabled.",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="Skip OpenEXR Z passes for full-timeline color-only rendering.",
    )
    return parser.parse_args(arguments)


def reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def bounds(object_: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    points = np.array(
        [tuple(object_.matrix_world @ Vector(corner)) for corner in object_.bound_box],
        dtype=np.float64,
    )
    return points.min(axis=0), points.max(axis=0)


def center_mesh_on_floor(object_: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    bpy.context.view_layer.objects.active = object_
    object_.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    minimum, maximum = bounds(object_)
    bottom_center = np.array(
        [(minimum[0] + maximum[0]) / 2, (minimum[1] + maximum[1]) / 2, minimum[2]]
    )
    object_.data.transform(Matrix.Translation(Vector((-bottom_center).tolist())))
    bpy.context.view_layer.update()
    return bounds(object_)


def import_sofa(asset_path: Path, object_width: float) -> bpy.types.Object:
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(asset_path))
    imported = [item for item in bpy.context.scene.objects if item not in before]
    meshes = [item for item in imported if item.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh was imported from {asset_path}")

    bpy.ops.object.select_all(action="DESELECT")
    for mesh in meshes:
        mesh.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    sofa = bpy.context.object
    sofa.name = "InsertedObject"

    minimum, maximum = center_mesh_on_floor(sofa)
    dimensions = maximum - minimum

    # Keep the longest horizontal dimension on local X, leaving local -Y as front.
    if dimensions[1] > dimensions[0]:
        sofa.data.transform(Matrix.Rotation(math.radians(90), 4, "Z"))
        minimum, maximum = center_mesh_on_floor(sofa)
        dimensions = maximum - minimum

    if dimensions[0] <= 1e-8:
        raise RuntimeError("Imported object has zero width")
    scale = object_width / dimensions[0]
    sofa.data.transform(Matrix.Scale(scale, 4))
    center_mesh_on_floor(sofa)
    return sofa


def orient_object_on_plane(
    object_: bpy.types.Object,
    anchor: np.ndarray,
    normal: np.ndarray,
    first_camera_position: np.ndarray,
    yaw_offset_degrees: float,
    ground_offset: float,
) -> None:
    normal = normal / np.linalg.norm(normal)
    target_front = first_camera_position - anchor
    target_front -= normal * float(target_front @ normal)
    target_front /= np.linalg.norm(target_front)

    up_alignment = Vector((0.0, 0.0, 1.0)).rotation_difference(Vector(normal.tolist()))
    current_front = np.array(
        tuple(up_alignment @ Vector((0.0, -1.0, 0.0))), dtype=np.float64
    )
    yaw = math.atan2(
        float(normal @ np.cross(current_front, target_front)),
        float(current_front @ target_front),
    )
    yaw += math.radians(yaw_offset_degrees)

    plane_rotation = Quaternion(Vector(normal.tolist()), yaw) @ up_alignment
    object_.rotation_mode = "QUATERNION"
    object_.rotation_quaternion = plane_rotation
    object_.location = Vector((anchor + normal * ground_offset).tolist())


def add_shadow_catcher(
    anchor: np.ndarray,
    normal: np.ndarray,
    size: float,
) -> bpy.types.Object:
    """Create a floor-aligned Cycles shadow receiver around the inserted object."""
    normal = normal / np.linalg.norm(normal)
    bpy.ops.mesh.primitive_plane_add(size=size, location=anchor.tolist())
    catcher = bpy.context.object
    catcher.name = "FloorShadowCatcher"
    catcher.rotation_mode = "QUATERNION"
    catcher.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(
        Vector(normal.tolist())
    )
    catcher.is_shadow_catcher = True

    material = bpy.data.materials.new("ShadowCatcherMaterial")
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = (0.72, 0.70, 0.66, 1.0)
        principled.inputs["Roughness"].default_value = 0.75
    catcher.data.materials.append(material)
    return catcher


def create_camera() -> bpy.types.Object:
    data = bpy.data.cameras.new("ReconstructedCamera")
    data.clip_start = 0.05
    data.clip_end = 100.0
    camera = bpy.data.objects.new("ReconstructedCamera", data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    return camera


def configure_camera(
    camera: bpy.types.Object,
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
    width: int,
    height: int,
) -> None:
    camera.matrix_world = Matrix(opencv_camera_to_blender(camera_to_world).tolist())
    parameters = blender_camera_parameters(intrinsics, width, height)
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = parameters["sensor_width_mm"]
    camera.data.lens = parameters["lens_mm"]
    camera.data.shift_x = parameters["shift_x"]
    camera.data.shift_y = parameters["shift_y"]
    bpy.context.scene.render.pixel_aspect_x = parameters["pixel_aspect_x"]
    bpy.context.scene.render.pixel_aspect_y = parameters["pixel_aspect_y"]


def add_lighting(anchor: np.ndarray, normal: np.ndarray) -> None:
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.75,
        0.75,
        0.75,
        1.0,
    )
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35

    light_data = bpy.data.lights.new("Softbox", type="AREA")
    light_data.energy = 900.0
    light_data.shape = "DISK"
    light_data.size = 4.0
    light = bpy.data.objects.new("Softbox", light_data)
    bpy.context.scene.collection.objects.link(light)
    light.location = Vector((anchor + normal * 3.5).tolist())
    direction = Vector(anchor.tolist()) - light.location
    light.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 1.2
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.scene.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(25), math.radians(-20), math.radians(25))


def configure_render(
    output_dir: Path,
    width: int,
    height: int,
    write_depth: bool,
    shadow_catcher: bool,
    cycles_samples: int,
):
    scene = bpy.context.scene
    if shadow_catcher:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = cycles_samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        # Radeon Cloud's Blender build may not include OpenImageDenoiser.
        # Low-sample contact shadows remain usable without the optional denoiser.
        scene.view_layers["ViewLayer"].cycles.use_denoising = False
    else:
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except TypeError:
            scene.render.engine = "BLENDER_EEVEE"

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.render.image_settings.color_depth = "8"

    scene.view_layers["ViewLayer"].use_pass_z = write_depth
    scene.use_nodes = True
    nodes = scene.node_tree.nodes
    nodes.clear()
    render_layers = nodes.new("CompositorNodeRLayers")
    composite = nodes.new("CompositorNodeComposite")
    scene.node_tree.links.new(render_layers.outputs["Image"], composite.inputs["Image"])

    if not write_depth:
        return None
    depth_output = nodes.new("CompositorNodeOutputFile")
    depth_output.base_path = str(output_dir / "depth")
    depth_output.format.file_format = "OPEN_EXR"
    # Blender 4.0 OpenEXR output exposes RGB/RGBA rather than the older BW mode.
    # A scalar Z pass is replicated across the RGB channels.
    depth_output.format.color_mode = "RGB"
    depth_output.format.color_depth = "32"
    scene.node_tree.links.new(render_layers.outputs["Depth"], depth_output.inputs[0])
    return depth_output


def main() -> None:
    args = parse_args()
    for path in (args.reconstruction, args.plane, args.asset):
        if not path.exists():
            raise FileNotFoundError(path)
    if not 0.0 <= args.anchor_u <= 1.0 or not 0.0 <= args.anchor_v <= 1.0:
        raise ValueError("anchor coordinates must be normalized to [0, 1]")
    if args.cycles_samples < 1:
        raise ValueError("cycles samples must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rgba_dir = args.output_dir / "rgba"
    depth_dir = args.output_dir / "depth"
    rgba_dir.mkdir(exist_ok=True)
    depth_dir.mkdir(exist_ok=True)

    reconstruction = np.load(args.reconstruction)
    intrinsics = reconstruction["intrinsics"]
    camera_poses = reconstruction["camera_poses"]
    if "resolution" in reconstruction.files:
        width, height = (int(value) for value in reconstruction["resolution"])
    else:
        depth_key = "depths" if "depths" in reconstruction.files else "depth_z"
        depths = np.asarray(reconstruction[depth_key]).squeeze()
        height, width = depths.shape[-2:]
    with args.plane.open() as file:
        plane = json.load(file)

    normal = np.asarray(plane["normal"], dtype=np.float64)
    offset = float(plane["offset"])
    anchor_pixel = np.array([args.anchor_u * width, args.anchor_v * height])
    anchor, ray_distance = intersect_pixel_with_plane(
        intrinsics[0],
        camera_poses[0],
        normal,
        offset,
        anchor_pixel[0],
        anchor_pixel[1],
    )

    reset_scene()
    sofa = import_sofa(args.asset, args.object_width)
    orient_object_on_plane(
        sofa,
        anchor,
        normal,
        camera_poses[0, :3, 3],
        args.yaw_offset_degrees,
        args.ground_offset,
    )
    if args.shadow_catcher:
        add_shadow_catcher(anchor, normal, max(12.0, args.object_width * 6.0))
    add_lighting(anchor, normal)
    camera = create_camera()
    depth_output = configure_render(
        args.output_dir,
        width,
        height,
        not args.no_depth,
        args.shadow_catcher,
        args.cycles_samples,
    )

    for index, (intrinsic, pose) in enumerate(zip(intrinsics, camera_poses)):
        configure_camera(camera, intrinsic, pose, width, height)
        bpy.context.scene.frame_set(index + 1)
        bpy.context.scene.render.filepath = str(rgba_dir / f"frame_{index:05d}.png")
        if depth_output is not None:
            depth_output.file_slots[0].path = f"frame_{index:05d}_depth_"
        bpy.ops.render.render(write_still=True)
        print(f"Rendered camera {index + 1}/{len(camera_poses)}")

    minimum, maximum = bounds(sofa)
    manifest = {
        "coordinate_system": "MapAnything world; OpenCV cam2world input",
        "anchor_normalized_uv": [args.anchor_u, args.anchor_v],
        "anchor_pixel_uv": anchor_pixel.tolist(),
        "anchor_world": anchor.tolist(),
        "anchor_ray_distance": float(ray_distance),
        "plane_normal": normal.tolist(),
        "plane_offset": offset,
        "object_width": args.object_width,
        "yaw_offset_degrees": args.yaw_offset_degrees,
        "ground_offset": args.ground_offset,
        "shadow_catcher": args.shadow_catcher,
        "render_engine": "CYCLES" if args.shadow_catcher else "BLENDER_EEVEE",
        "cycles_samples": args.cycles_samples if args.shadow_catcher else None,
        "object_world_bounds": [minimum.tolist(), maximum.tolist()],
        "frame_count": int(len(camera_poses)),
        "resolution": [width, height],
        "rgba_dir": str(rgba_dir),
        "depth_dir": str(depth_dir),
        "depth_written": not args.no_depth,
    }
    with (args.output_dir / "render_manifest.json").open("w") as file:
        json.dump(manifest, file, indent=2)
    print(f"Manifest: {args.output_dir / 'render_manifest.json'}")


if __name__ == "__main__":
    main()
