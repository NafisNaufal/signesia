"""Blender (headless) avatar render: raw MediaPipe depth (left) vs repaired depth (right), one clip.

    blender -b -P scripts/blender_avatar.py -- clip_avatar.npz out/clip_avatar [--view oblique|front|side] [--gpu]

Joints are spheres and bones are cylinders placed from the landmarks every frame (no rig, no retargeting,
so nothing is hidden: bone length changes are exactly what the depth does to the skeleton). Writes
``<out>_<first>-<last>.mp4`` and ``<out>_still.png``. Skeleton only, no source video.
"""

import math
import sys

import bpy
import numpy as np
from mathutils import Vector

BG = (0.969, 0.965, 0.949)
BEFORE, AFTER = (0.76, 0.42, 0.16), (0.17, 0.42, 0.69)
GAP = 3.4  # horizontal distance between the two figures, in shoulder widths
BODY_R, HAND_R, JOINT_R, FACE_R = 0.045, 0.014, 0.03, 0.012


def args():
    rest = sys.argv[sys.argv.index("--") + 1:]
    opts = {"--view": "oblique"}
    pos = []
    i = 0
    while i < len(rest):
        if rest[i] == "--view":
            opts["--view"] = rest[i + 1]
            i += 2
        elif rest[i] == "--gpu":
            opts["--gpu"] = True
            i += 1
        else:
            pos.append(rest[i])
            i += 1
    return pos[0], pos[1], opts


def material(color, name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.6
    return mat


class Figure:
    """One skeleton made of sphere joints and cylinder bones, updated from arrays each frame."""

    def __init__(self, data, offset, color, name):
        self.x, self.y, self.z = data
        self.offset = offset
        mat = material(color, name)
        self.body = [int(i) for i in np.unique(DATA["body_edges"])]
        self.hands = [int(i) for i in np.unique(DATA["hand_edges"])]
        self.face = [int(i) for i in DATA["face"]]
        self.edges = [(int(a), int(b), BODY_R) for a, b in DATA["body_edges"]] + \
                     [(int(a), int(b), HAND_R) for a, b in DATA["hand_edges"]]
        self.joints = {i: (JOINT_R if i in self.body else HAND_R * 1.4) for i in self.body + self.hands}
        self.joints.update({i: FACE_R for i in self.face})
        self.joint_obj, self.bone_obj = {}, []
        for i, r in self.joints.items():
            bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=12, ring_count=8)
            obj = bpy.context.object
            obj.data.materials.append(mat)
            obj.name = f"{name}_j{i}"
            self.joint_obj[i] = (obj, r)
        for a, b, r in self.edges:
            bpy.ops.mesh.primitive_cylinder_add(radius=1, depth=1, vertices=12)
            obj = bpy.context.object
            obj.data.materials.append(mat)
            obj.rotation_mode = "QUATERNION"
            obj.name = f"{name}_b{a}_{b}"
            self.bone_obj.append((obj, a, b, r))

    def point(self, f, i):
        # Blender: x right, y = depth (away from camera), z up. Data depth is smaller = closer to camera.
        p = (self.x[f, i], self.z[f, i], self.y[f, i])
        return None if not np.all(np.isfinite(p)) else Vector((p[0] + self.offset, p[1], p[2]))

    def update(self, f):
        pts = {i: self.point(f, i) for i in self.joints}
        for i, (obj, r) in self.joint_obj.items():
            p = pts[i]
            obj.scale = (0, 0, 0) if p is None else (r, r, r)
            if p is not None:
                obj.location = p
        for obj, a, b, r in self.bone_obj:
            pa, pb = pts[a], pts[b]
            if pa is None or pb is None or (pb - pa).length < 1e-6:
                obj.scale = (0, 0, 0)
                continue
            d = pb - pa
            obj.location = (pa + pb) / 2
            obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
            obj.scale = (r, r, d.length)


def setup_scene(n_frames, view):
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 0, n_frames - 1
    scene.render.fps = 15
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (*BG, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world
    bpy.ops.object.light_add(type="SUN", location=(2, -6, 6))
    sun = bpy.context.object
    sun.rotation_euler = (math.radians(55), 0, math.radians(25))
    sun.data.energy = 3.0
    az = {"front": 0, "oblique": 38, "side": 90}[view]
    dist, target = 9.5, Vector((GAP / 2 - GAP / 2, 0, 0.0))
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 11.0 if view != "side" else 7.5
    a = math.radians(az)
    cam.location = (target.x + dist * math.sin(a), target.y - dist * math.cos(a), 0.9 if view == "front" else 1.6)
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = 1280, 640
    scene.view_settings.view_transform = "Standard"
    return scene


def enable_gpu(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                print("DEVICE", kind)
                return
        except Exception as exc:  # noqa: BLE001
            print("no", kind, exc)
    print("DEVICE CPU")


def main():
    npz, out, opts = args()
    global DATA
    DATA = dict(np.load(npz))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    n = DATA["x"].shape[0]
    # centre the two figures: left raw, right repaired
    left = Figure((DATA["x"], DATA["y"], DATA["raw"]), -GAP / 2, BEFORE, "raw")
    right = Figure((DATA["x"], DATA["y"], DATA["rep"]), GAP / 2, AFTER, "rep")
    scene = setup_scene(n, opts["--view"])
    enable_gpu(scene)

    def on_frame(s, *_):
        left.update(s.frame_current)
        right.update(s.frame_current)

    bpy.app.handlers.frame_change_pre.append(on_frame)
    # still frame: where the raw wrists reach furthest in depth
    span = np.nanmax(np.abs(DATA["raw"][:, [15, 16]]), axis=1)
    still = int(np.nanargmax(np.nan_to_num(span)))
    scene.frame_set(still)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = out + "_still.png"
    bpy.ops.render.render(write_still=True)
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"  # switching file_format resets the container, so set it again
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.filepath = out + "_"  # Blender appends the frame range and the extension
    bpy.ops.render.render(animation=True)
    print("RENDERED", out)


main()
