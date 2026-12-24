"""Headless Blender smoke test: render one sphere with Cycles (GPU if available), print the device.

    blender -b -P scripts/blender_smoketest.py -- out.png
"""
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1)
bpy.ops.object.camera_add(location=(0, -5, 0), rotation=(1.5708, 0, 0))
bpy.context.scene.camera = bpy.context.object
bpy.ops.object.light_add(type="SUN", location=(2, -3, 4))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 16
scene.render.resolution_x = scene.render.resolution_y = 256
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
            print("DEVICE", kind, [d.name for d in gpus])
            break
    except Exception as exc:  # noqa: BLE001
        print("no", kind, exc)
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("RENDERED", out)
