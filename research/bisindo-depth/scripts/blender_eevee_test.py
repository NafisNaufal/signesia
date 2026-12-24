"""Check whether Blender can render with Eevee headless (needs a GPU/EGL context)."""
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add()
bpy.ops.object.camera_add(location=(0, -5, 0), rotation=(1.5708, 0, 0))
bpy.context.scene.camera = bpy.context.object
bpy.ops.object.light_add(type="SUN")
bpy.context.scene.render.engine = "BLENDER_EEVEE_NEXT"
bpy.context.scene.render.resolution_x = bpy.context.scene.render.resolution_y = 256
bpy.context.scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("EEVEE_OK")
