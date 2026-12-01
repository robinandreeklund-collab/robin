"""Skriver ut näten ur bakning.blend (baka_hud.py: MetaHuman-huvudet och den passade skanningen) som npz för
projicera_hud.py. Körs i Blender:

  "C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe" -b --python twin\\metahuman\\exportera_nat.py
"""
import bpy
import numpy as np

B = r"C:\Users\robin\Documents\robin\twin\private\metahuman\bake"
bpy.ops.wm.open_mainfile(filepath=B + r"\bakning.blend")
mh = bpy.data.objects["SKM_MHC_Robin_FaceMesh_LOD0"]
scan = next(o for o in bpy.data.objects if o.type == "MESH" and "LOD" not in o.name)


def nat(o):
    me = o.data
    me.calc_loop_triangles()
    mw = np.array(o.matrix_world)
    v = np.array([p.co[:] for p in me.vertices])
    v = v @ mw[:3, :3].T + mw[:3, 3]
    tris = np.array([t.vertices[:] for t in me.loop_triangles])
    loops = np.array([t.loops[:] for t in me.loop_triangles])
    uv = np.array([d.uv[:] for d in me.uv_layers.active.data])
    return v, tris, uv[loops]


mv, mt, muv = nat(mh)
sv, st, suv = nat(scan)
np.savez_compressed(B + r"\nat.npz", mv=mv, mt=mt, muv=muv, sv=sv, st=st, suv=suv)
print("KLART", mv.shape, mt.shape, sv.shape, st.shape)
