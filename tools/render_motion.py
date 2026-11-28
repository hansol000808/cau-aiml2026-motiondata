"""Render the same course FBX character from three synchronized 3D pose arrays in Blender."""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def command_line():
    p = argparse.ArgumentParser()
    p.add_argument("--fbx", required=True, type=Path)
    p.add_argument("--texture", type=Path, help="Optional course character diffuse texture")
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--basic", required=True, type=Path)
    p.add_argument("--custom", required=True, type=Path)
    p.add_argument("--frame-ids", type=Path, help="Original frame numbers, required for .npy inputs")
    p.add_argument("--frames", required=True, nargs="+", type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--width", type=int, default=1500)
    p.add_argument("--height", type=int, default=750)
    p.add_argument("--engine", choices=["CYCLES", "CYCLES_FAST", "BLENDER_WORKBENCH"], default="CYCLES")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


def scene_setup(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES" if args.engine.startswith("CYCLES") else args.engine
    if args.engine.startswith("CYCLES"):
        scene.cycles.device = "CPU"
        scene.cycles.samples = 4 if args.engine == "CYCLES_FAST" else 12
        scene.cycles.use_denoising = args.engine != "CYCLES_FAST"
        scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Neutral light")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.86, 0.89, 0.96, 1)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.7
    light = bpy.data.lights.new("Window", "AREA")
    light.energy, light.shape, light.size = 390, "DISK", 6
    obj = bpy.data.objects.new("Window", light)
    scene.collection.objects.link(obj)
    obj.location = (-2.7, -4, 5)
    obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()
    return scene


def material(name, color, strength=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = 0.83
    if strength:
        shader.inputs["Emission Color"].default_value = (*color, 1)
        shader.inputs["Emission Strength"].default_value = strength
    return mat


def character(fbx, texture):
    previous = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(fbx.resolve()), use_anim=False, use_image_search=False)
    new_objects = set(bpy.data.objects) - previous
    arm = next(o for o in new_objects if o.type == "ARMATURE")
    meshes = [o for o in new_objects if o.type == "MESH"]
    if texture and texture.is_file():
        image = bpy.data.images.load(str(texture.resolve()), check_existing=True)
        image.alpha_mode = "NONE"
        skin = material("Course character", (0.35, 0.42, 0.55))
        tree = skin.node_tree
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tree.links.new(tex.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
        for mesh in meshes:
            mesh.data.materials.clear()
            mesh.data.materials.append(skin)
    return arm


def make_camera(scene, arrays, width, height):
    # Rotating the whole view by 9 degrees reveals depth without hiding the lateral raise.
    azimuth = math.radians(9)
    elevation = math.radians(4)
    right = Vector((math.cos(azimuth), math.sin(azimuth), 0))
    forward_to_camera = Vector((math.sin(azimuth)*math.cos(elevation),
                                -math.cos(azimuth)*math.cos(elevation),
                                math.sin(elevation)))
    low = min(float(a[:, :, 1].min()) for a in arrays) - 0.14
    high = max(float(a[:, :, 1].max()) for a in arrays) + 0.20
    view_height = high - low
    total_width = view_height * width/height
    cam = bpy.data.cameras.new("Shared orthographic camera")
    obj = bpy.data.objects.new(cam.name, cam)
    scene.collection.objects.link(obj)
    target = Vector((0, 0, (low+high)/2))
    obj.location = target + 10 * forward_to_camera
    obj.rotation_euler = (-forward_to_camera).to_track_quat("-Z","Y").to_euler()
    cam.type, cam.ortho_scale = "ORTHO", total_width
    scene.camera = obj
    return right, total_width/3


def line(start, end, radius, mat):
    vector = end - start
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=radius, depth=vector.length,
                                        location=(start+end)/2)
    obj = bpy.context.object
    obj.rotation_euler = vector.to_track_quat("Z","Y").to_euler()
    obj.data.materials.append(mat)
    return obj


def floor_grid(right, center, panel_width, primary, secondary):
    depth = Vector((-right.y, right.x, 0))
    half = panel_width*0.43
    for y in [-0.55, -0.275, 0, 0.275, 0.55]:
        a = center + y*depth
        line(a-right*half, a+right*half, 0.005 if y==0 else 0.0016,
             primary if y==0 else secondary)
    for x in np.linspace(-half, half, 7):
        a = center + float(x)*right
        line(a-depth*0.55, a+depth*0.55, 0.0016, secondary)


def make_rig(arm):
    # Pose vectors are transformed back into the imported rig's local coordinate frame.
    base = arm.matrix_world.copy()
    bones = {b.name.split(":")[-1]:b for b in arm.pose.bones}
    return arm, base, bones


def place_character(rig, xyz, offset, scale):
    arm, base, bones = rig
    bpy.context.view_layer.update()
    pelvis = (xyz[23] + xyz[24])/2
    shoulder = (xyz[11] + xyz[12])/2
    up = (shoulder-pelvis).normalized()
    left = xyz[11]-xyz[12]
    left = (left-up*up.dot(left)).normalized()
    backwards = up.cross(left).normalized()
    torso = Matrix((left,backwards,up)).transposed().to_quaternion()
    inv = base.to_quaternion().inverted()
    directions = {}
    for side, d in [("Left",0),("Right",1)]:
        for segment, a, b in [("Arm",11,13), ("ForeArm",13,15), ("Hand",15,19),
                               ("UpLeg",23,25), ("Leg",25,27), ("Foot",27,31)]:
            directions[side+segment] = (xyz[b+d]-xyz[a+d]).normalized()
    # We retain the rest lengths and only rotate joints. Each panel uses the same scale.
    # The lowest measured toe is used as the vertical anchor for the avatar.
    for bone in bones.values():
        bone.matrix_basis = Matrix.Identity(4)
    arm.matrix_world = Matrix.Scale(scale, 4) @ base
    bpy.context.view_layer.update()
    for name in ["Hips","LeftArm","RightArm","LeftForeArm","RightForeArm","LeftHand",
                 "RightHand","LeftUpLeg","RightUpLeg","LeftLeg","RightLeg","LeftFoot","RightFoot"]:
        bone = bones[name]
        rest = bone.bone.matrix_local.to_quaternion()
        basis = inv @ torso @ base.to_quaternion() @ rest
        if name != "Hips":
            current_dir = basis @ Vector((0,1,0))
            target_dir = inv @ directions[name]
            basis = current_dir.rotation_difference(target_dir) @ basis
        mat = basis.to_matrix().to_4x4()
        mat.translation = bone.head.copy()
        bone.matrix = mat
        bpy.context.view_layer.update()
    hip_actual = (arm.matrix_world @ bones["LeftUpLeg"].head + arm.matrix_world @ bones["RightUpLeg"].head)/2
    toe_left = xyz[31].z <= xyz[32].z
    toe_actual = arm.matrix_world @ bones["LeftToeBase" if toe_left else "RightToeBase"].head
    delta = pelvis - hip_actual
    delta.z = xyz[31 if toe_left else 32].z-toe_actual.z
    arm.matrix_world = Matrix.Translation(offset + delta) @ arm.matrix_world


def main():
    args = command_line()
    arrays = []
    ids = None if args.frame_ids is None else np.load(args.frame_ids)
    for path in (args.raw,args.basic,args.custom):
        if path.suffix.lower() == ".csv":
            data = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig")
            data = np.sort(data, order=["frame","landmark"])
            frame_numbers = np.unique(data["frame"].astype(int))
            if ids is None:
                ids = frame_numbers
            if not np.array_equal(ids, frame_numbers) or not np.array_equal(
                data["landmark"], np.tile(np.arange(33),len(ids))
            ) or not np.array_equal(data["frame"], np.repeat(ids, 33)):
                raise ValueError(f"Inconsistent source frames or landmarks in {path}")
            a = np.column_stack([data[axis] for axis in "xyz"]).reshape(-1,33,3)
        else:
            a = np.load(path)
        arrays.append(a)
    if ids is None:
        raise ValueError("Provide --frame-ids for .npy arrays")
    if any(a.shape != (len(ids),33,3) for a in arrays) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Input must contain the same detected frames for all three conditions")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Non-finite XYZ")
    lookup = {int(frame):i for i,frame in enumerate(ids)}
    args.out.mkdir(parents=True, exist_ok=True)
    scene = scene_setup(args)
    right, panel_width = make_camera(scene, arrays, args.width, args.height)
    origins = [right*(panel_width*i) for i in (-1,0,1)]
    primary, secondary = material("Ground", (0.11,0.31,0.33)), material("Grid", (0.58,0.67,0.72))
    markers = material("Measured toe", (0.96,0.26,0.03), 0.25)
    rigs, marker_pairs = [], []
    for origin in origins:
        rigs.append(make_rig(character(args.fbx, args.texture)))
        floor_grid(right, origin, panel_width, primary, secondary)
        pair=[]
        for side in range(2):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=10, radius=0.014)
            sphere = bpy.context.object
            sphere.data.materials.append(markers)
            pair.append(sphere)
        marker_pairs.append(pair)
    raw = arrays[0]
    legs = np.linalg.norm(raw[:,23]-raw[:,25],axis=1)+np.linalg.norm(raw[:,25]-raw[:,27],axis=1)
    scale = float(np.median(legs))/0.824
    for frame in args.frames:
        for array, rig, origin, pair in zip(arrays, rigs, origins, marker_pairs):
            pose = [Vector((x,z,y)) for x,y,z in array[lookup[frame]]]
            place_character(rig, pose, origin, scale)
            for index, dot in enumerate(pair):
                dot.location = origin+pose[31+index]
        scene.render.filepath = str((args.out / f"frame_{frame:04d}.png").resolve())
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED frame {frame} -> {scene.render.filepath}", flush=True)


if __name__ == "__main__":
    main()
