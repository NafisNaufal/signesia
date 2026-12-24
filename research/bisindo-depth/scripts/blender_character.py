"""Rigged mannequin renders (Blender, headless): raw MediaPipe depth (left) vs repaired depth (right).

    blender -b -P scripts/blender_character.py -- NPZ_DIR OUT_DIR [--clip NAME ...] [--shard I/N] [--view oblique|front|side]

Two identical characters (armature + skinned body mesh with full finger rig) are built once and driven per frame
from a clip's landmarks: every bone keeps its fixed length (``proportions.json``, from the repaired skeleton) and is
aimed at its child landmark, so raw depth shows up as wrong bone directions, not stretching. The torso is a fixed
bust (hips are rarely in frame); the head is rigid (no expressions). Undetected hands are hidden for those frames,
body bones hold their last direction. Writes ``<clip>.mp4`` and ``<clip>.png`` (middle frame) per clip, skipping
clips that already have an mp4. No source video is used.
"""

import glob
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(sys.argv[sys.argv.index("-P") + 1])) if "-P" in sys.argv else os.getcwd()
sys.path.insert(0, HERE)
import avatar_rig as rig  # noqa: E402

BG = (0.969, 0.965, 0.949)
SKIN = {"raw": (0.86, 0.50, 0.24), "rep": (0.27, 0.52, 0.80)}
DARK = (0.08, 0.09, 0.11)
GAP = 5.4  # distance between the two characters, shoulder widths (an extended arm reaches ~2.8)
HIDDEN = 1e-2  # scale of a hidden hand
FPS = 15  # playback rate, slowed like the matplotlib slides videos


def basis(x, y):
    """Right-handed 3x3 with columns (x, y orthogonalised, x cross y): a bone's local axes (Y runs along the bone)."""

    x = Vector(x).normalized()
    y = Vector(y)
    y = (y - x * y.dot(x)).normalized()
    return Matrix((x, y, x.cross(y))).transposed()


class Character:
    def __init__(self, name, color, offset, lengths):
        self.name, self.offset, self.lengths = name, Vector((offset, 0, 0)), lengths
        self.specs = rig.bones()
        self.by_name = {b["name"]: b for b in self.specs}
        self.material = self._material(color)
        self.feature_material = self._material(DARK, f"{name}_dark")
        self._build_rest()
        self.arm = self._build_armature()
        self.mesh = self._build_mesh()
        self.last = {}  # bone name -> last valid unit direction
        self.last_frame = None

    def _material(self, color, name=None):
        mat = bpy.data.materials.new(name or f"{self.name}_skin")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = 0.55
        return mat

    def length(self, spec):
        return rig.TORSO_LENGTH if spec["kind"] == "chest" else self.lengths[spec["key"]]

    def _build_rest(self):
        """Rest head/tail per bone in armature space (shoulder midpoint at the origin)."""

        for b in self.specs:
            direction = Vector(b["rest"]).normalized()
            if b["parent"] is None:
                head = Vector((0, 0, 0))
            else:
                parent = self.by_name[b["parent"]]
                head = parent["rest_head"] if b["attach"] == "head" else parent["rest_tail"]
            b["rest_head"], b["rest_tail"], b["rest_dir"] = head, head + direction * self.length(b), direction

    def _build_armature(self):
        data = bpy.data.armatures.new(f"{self.name}_rig")
        obj = bpy.data.objects.new(f"{self.name}_rig", data)
        bpy.context.scene.collection.objects.link(obj)
        obj.location = self.offset
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        for b in self.specs:
            eb = data.edit_bones.new(b["name"])
            eb.head, eb.tail = b["rest_head"], b["rest_tail"]
            if b["parent"]:
                eb.parent = data.edit_bones[b["parent"]]
        bpy.ops.object.mode_set(mode="OBJECT")
        for b in self.specs:
            bone = data.bones[b["name"]]
            b["rest_matrix"] = bone.matrix_local.copy()  # armature space
            b["rest_rot"] = bone.matrix_local.to_3x3()
        return obj

    # ---- mesh -------------------------------------------------------------------------------------------------
    def _build_mesh(self):
        me = bpy.data.meshes.new(f"{self.name}_body")
        obj = bpy.data.objects.new(f"{self.name}_body", me)
        bpy.context.scene.collection.objects.link(obj)
        for b in self.specs:
            obj.vertex_groups.new(name=b["name"])
        bm = bmesh.new()
        dl = bm.verts.layers.deform.verify()
        index = {b["name"]: i for i, b in enumerate(self.specs)}

        def assign(verts, bone):
            for v in verts:
                v[dl][index[bone]] = 1.0

        def segment(bone, head, tail, r_head, r_tail, ends=True):
            d = tail - head
            if d.length < 1e-6:
                return
            rot = Vector((0, 0, 1)).rotation_difference(d).to_matrix().to_4x4()
            m = Matrix.Translation((head + tail) / 2) @ rot
            cone = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=14, radius1=r_head, radius2=r_tail,
                                         depth=d.length, matrix=m)["verts"]
            assign(cone, bone)
            if ends:
                ball = bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=8, radius=r_tail * 1.02,
                                                 matrix=Matrix.Translation(tail))["verts"]
                assign(ball, bone)

        features = set()

        def ellipsoid(bone, centre, radii, feature=False):
            m = Matrix.Translation(centre) @ Matrix.Diagonal((*radii, 1.0))
            verts = bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=1.0, matrix=m)["verts"]
            assign(verts, bone)
            if feature:
                features.update(verts)

        for b in self.specs:
            h, t, r = b["rest_head"], b["rest_tail"], b["radius"]
            if b["name"] == "chest":  # elliptical bust, shoulders wider than deep
                m = Matrix.Translation((h + t) / 2) @ Matrix.Rotation(math.pi, 4, "X") @ Matrix.Diagonal((0.50, 0.27, rig.TORSO_LENGTH / 2, 1.0))
                assign(bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=28, radius1=1.0, radius2=1.0,
                                             depth=2.0, matrix=m)["verts"], "chest")
                ellipsoid("chest", h, (0.50, 0.27, 0.15))  # rounded top
                ellipsoid("chest", t, (0.50, 0.27, 0.15))  # rounded bottom
            elif b["name"] == "head":
                length = (t - h).length
                centre = (h + t) / 2 + Vector((0, 0, 0.04))
                ellipsoid("head", centre, (0.20, 0.24, length * 0.62))
                for sx in (-1, 1):  # eyes
                    ellipsoid("head", centre + Vector((sx * 0.075, -0.205, 0.07)), (0.032, 0.02, 0.032), feature=True)
                nose = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=10, radius1=0.035, radius2=0.01,
                                             depth=0.09, matrix=Matrix.Translation(centre + Vector((0, -0.25, -0.03))) @ Matrix.Rotation(math.pi / 2, 4, "X"))["verts"]
                assign(nose, "head")
                ellipsoid("head", centre + Vector((0, -0.2, -0.105)), (0.07, 0.02, 0.014), feature=True)  # mouth
            else:
                segment(b["name"], h, t, r, r * 0.88)
        for f in bm.faces:
            if all(v in features for v in f.verts):
                f.material_index = 1
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        me.materials.append(self.material)
        me.materials.append(self.feature_material)
        mod = obj.modifiers.new("rig", "ARMATURE")
        mod.object = self.arm
        obj.parent = self.arm
        return obj

    # ---- per-frame pose ---------------------------------------------------------------------------------------
    def pose(self, P):
        """P: (544, 3) landmark positions in Blender axes for this frame (NaN = undetected)."""

        ok = lambda i: bool(np.all(np.isfinite(P[i])))  # noqa: E731
        v = lambda i: Vector(P[i].tolist())  # noqa: E731
        hands_ok = {"L": ok(rig.LEFT_HAND) and ok(rig.LEFT_HAND + 5), "R": ok(rig.RIGHT_HAND) and ok(rig.RIGHT_HAND + 5)}
        shoulders = ok(11) and ok(12)
        mid = (v(11) + v(12)) / 2 if shoulders else None
        origin = mid if shoulders else self.last_frame["origin"] if self.last_frame else Vector((0, 0, 0))
        solved = {}
        for b in self.specs:
            name, kind = b["name"], b["kind"]
            scale = 1.0
            hand = b["group"].startswith("hand")
            if hand and not hands_ok[b["group"][-1]]:
                scale = HIDDEN
            head = (Vector((0, 0, 0)) if b["parent"] is None else
                    solved[b["parent"]]["head" if b["attach"] == "head" else "tail"])
            if kind == "chest":
                x = v(11) - v(12) if shoulders else self.last.get("chest_x", Vector((1, 0, 0)))
                self.last["chest_x"] = x
                rot = basis(x, (0, 0, -1)) @ basis((1, 0, 0), (0, 0, -1)).transposed() @ b["rest_rot"]
                direction = rot.col[1].normalized()
                head = Vector((0, 0, 0))  # chest sits at the shoulder midpoint (armature origin)
            elif kind == "head":
                a, c = b["pair"]
                if all(ok(i) for i in (a, c, rig.EYE_R, rig.EYE_L)):
                    xt, yt = v(rig.EYE_L) - v(rig.EYE_R), v(c) - v(a)
                    self.last["head_frame"] = (xt, yt)
                xt, yt = self.last.get("head_frame", ((1, 0, 0), (0, 0, 1)))
                rot = basis(xt, yt) @ basis((1, 0, 0), (0, 0, 1)).transposed() @ b["rest_rot"]
                direction = rot.col[1].normalized()
            else:
                a, c = b["pair"]
                if ok(a) and ok(c) and (v(c) - v(a)).length > 1e-9:
                    d = (v(c) - v(a)).normalized()
                    self.last[name] = d
                d = self.last.get(name, Vector(b["rest"]).normalized())
                rot = Vector(b["rest_dir"]).rotation_difference(d).to_matrix() @ b["rest_rot"]
                direction = d
            length = self.length(b) * scale
            tail = head + direction * length
            solved[name] = {"head": head, "tail": tail, "rot": rot, "scale": scale}
            pose_matrix = Matrix.Translation(head) @ rot.to_4x4() @ Matrix.Diagonal((scale, scale, scale, 1.0))
            if b["parent"] is None:
                basis_m = b["rest_matrix"].inverted() @ pose_matrix
            else:
                p = self.by_name[b["parent"]]
                parent_pose = solved[b["parent"]]["pose_matrix"]
                basis_m = (parent_pose @ p["rest_matrix"].inverted() @ b["rest_matrix"]).inverted() @ pose_matrix
            solved[name]["pose_matrix"] = pose_matrix
            self.arm.pose.bones[name].matrix_basis = basis_m
        # shift the whole character to the shoulder midpoint of this frame
        self.arm.location = self.offset + origin  # the mesh follows through its armature parent
        self.last_frame = {"origin": origin}


def landmarks(npz, key):
    """(T, 544, 3) in Blender axes: x right, depth away from the camera (data depth is smaller = closer), z up."""

    x, y, z = npz["x"], npz["y"], npz[key]
    P = np.stack([x, z, y], axis=-1).astype(np.float64)
    mid = (P[:, 11] + P[:, 12]) / 2
    return np.concatenate([P, mid[:, None]], axis=1)


def make_text(body, x, z, size, name):
    curve = bpy.data.curves.new(name, "FONT")
    curve.body = body
    curve.size = size
    curve.align_x = "CENTER"
    obj = bpy.data.objects.new(name, curve)
    obj.location = (x, 0, z)
    obj.rotation_euler = (math.pi / 2, 0, 0)
    mat = bpy.data.materials.new(name + "_m")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*DARK, 1)
    curve.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def setup_scene(view, res):
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 24
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    cam_bg, amb = nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeBackground")
    cam_bg.inputs["Color"].default_value = (*BG, 1)
    amb.inputs["Color"].default_value = (0.78, 0.80, 0.84, 1)
    amb.inputs["Strength"].default_value = 0.55
    path, mix, out = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(amb.outputs["Background"], mix.inputs[1])
    nt.links.new(cam_bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    scene.world = world
    scene.view_settings.view_transform = "Standard"
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 2.6
    sun_data.angle = math.radians(25)
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (math.radians(50), 0, math.radians(-30))
    bpy.context.scene.collection.objects.link(sun)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = {"front": 11.4, "oblique": 11.4, "side": 5.6}[view]
    cam = bpy.data.objects.new("cam", cam_data)
    az = math.radians({"front": 0, "oblique": 35, "side": 90}[view])
    dist, target = 12.0, Vector((0, 0, 0.1))
    cam.location = (target.x + dist * math.sin(az), target.y - dist * math.cos(az), target.z + 0.9)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    return scene


def render_clip(scene, chars, labels, npz_path, out_dir):
    clip = os.path.splitext(os.path.basename(npz_path))[0]
    final = os.path.join(out_dir, clip + ".mp4")
    if os.path.exists(final):
        return "skipped"
    npz = dict(np.load(npz_path))
    arrays = {"raw": landmarks(npz, "raw"), "rep": landmarks(npz, "rep")}
    n = arrays["raw"].shape[0]
    for c in chars.values():
        c.last, c.last_frame = {}, None
    scene.frame_start, scene.frame_end = 0, n - 1

    def on_frame(s, *_):
        f = min(max(s.frame_current, 0), n - 1)
        for key, c in chars.items():
            c.pose(arrays[key][f])
        labels["clip"].data.body = f"{clip}  ·  frame {f + 1}/{n}"

    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(on_frame)
    mid = n // 2
    scene.frame_set(mid)  # fires on_frame
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = os.path.join(out_dir, clip + ".png")
    bpy.ops.render.render(write_still=True)
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.filepath = os.path.join(out_dir, clip + "_")
    bpy.ops.render.render(animation=True)
    made = glob.glob(os.path.join(out_dir, clip + "_*.mp4"))
    os.replace(made[0], final)
    return n


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    npz_dir, out_dir = argv[0], argv[1]
    opts = {"clips": [], "shard": (0, 1), "view": "oblique", "res": (1920, 800)}
    i = 2
    while i < len(argv):
        if argv[i] == "--clip":
            opts["clips"].append(argv[i + 1])
            i += 2
        elif argv[i] == "--shard":
            a, b = argv[i + 1].split("/")
            opts["shard"] = (int(a), int(b))
            i += 2
        elif argv[i] == "--view":
            opts["view"] = argv[i + 1]
            i += 2
        else:
            raise SystemExit(f"unknown argument {argv[i]}")
    os.makedirs(out_dir, exist_ok=True)
    lengths = json.load(open(os.path.join(npz_dir, "proportions.json")))["lengths"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = setup_scene(opts["view"], opts["res"])
    chars = {"raw": Character("raw", SKIN["raw"], -GAP / 2, lengths), "rep": Character("rep", SKIN["rep"], GAP / 2, lengths)}
    labels = {"raw": make_text("Raw MediaPipe depth", -GAP / 2, 1.75, 0.36, "t_raw"),
              "rep": make_text("Repaired depth", GAP / 2, 1.75, 0.36, "t_rep"),
              "clip": make_text("", 0, -1.95, 0.24, "t_clip")}
    files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    if opts["clips"]:
        files = [os.path.join(npz_dir, c + ".npz") for c in opts["clips"]]
    shard, shards = opts["shard"]
    for idx, path in enumerate(files):
        if idx % shards != shard:
            continue
        t0 = time.time()
        try:
            result = render_clip(scene, chars, labels, path, out_dir)
            print(json.dumps({"clip": os.path.basename(path)[:-4], "frames": result, "sec": round(time.time() - t0, 1)}), flush=True)
        except Exception as exc:  # noqa: BLE001 - logged, never silently repaired
            print(json.dumps({"clip": os.path.basename(path)[:-4], "error": f"{type(exc).__name__}: {exc}"}), flush=True)
    print("DONE", flush=True)


main()
