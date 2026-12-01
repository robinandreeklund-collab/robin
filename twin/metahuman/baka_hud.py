"""Bakar Robins riktiga hud från fotogrammetrihuvudet (huvud_ue.fbx, forbered_huvud.py) till MetaHuman-ansiktets
UV-layout (SKM_MHC_Robin_FaceMesh.fbx, ue_exportera.py). Körs i Blender:

  "C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe" -b --python twin\\metahuman\\baka_hud.py

1. Läser in båda näten (samma koordinater: Blender = UE med speglad y, meter).
2. Passar skanningen mot MetaHuman-huvudet med ICP (rotation, förflyttning, skala) på ansiktets framsida.
3. Bakar skanningens färg (emission) och en täckningsmask (vit emission) till huvudets UV, 4096 px, Cycles.
Resultat i twin/private/metahuman/bake/: skanning_bc.png, skanning_mask.png. Kompositen görs av hud_komposit.py.
"""
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np
from mathutils.kdtree import KDTree

D = Path(r"C:\Users\robin\Documents\robin\twin\private\metahuman")
B = D / "bake"
RES = 4096


def importera(path):
    fore = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(path))
    return [o for o in bpy.data.objects if o not in fore]


def huvudnat(objs):
    """MetaHuman-nätet: det med flest hörn; huvudhudens material är det som heter head/skin."""
    m = max((o for o in objs if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    names = [s.material.name if s.material else "" for s in m.material_slots]
    idx = next((i for i, n in enumerate(names) if "head" in n.lower() and "lod" not in n.lower()), None)
    if idx is None:
        idx = next((i for i, n in enumerate(names) if "skin" in n.lower() or "head" in n.lower()), 0)
    print("MH-objekt", m.name, "material", names, "huvud =", names[idx])
    return m, idx


def varldspunkter(o, sel=None):
    mw = o.matrix_world
    me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    v = np.array([(mw @ p.co)[:] for p in me.vertices])
    return v if sel is None else v[sel]


def icp(src, dst, iters=40, med_skala=False):
    """Likformighetstransform (s, R, t) som för src mot dst; dst i ett KD-träd."""
    kd = KDTree(len(dst))
    for i, p in enumerate(dst):
        kd.insert(p, i)
    kd.balance()
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    for k in range(iters):
        cur = s * src @ R.T + t
        nn = np.array([kd.find(p)[0][:] for p in cur])
        d = np.linalg.norm(cur - nn, axis=1)
        keep = d < max(np.percentile(d, 80), 0.002)
        a, b = cur[keep], nn[keep]
        ma, mb = a.mean(0), b.mean(0)
        A, Bm = a - ma, b - mb
        U, S, Vt = np.linalg.svd(A.T @ Bm)
        dR = (U @ Vt).T
        if np.linalg.det(dR) < 0:
            Vt[-1] *= -1
            dR = (U @ Vt).T
        ds = S.sum() / (A ** 2).sum() if med_skala else 1.0
        dt = mb - ds * ma @ dR.T
        s, R, t = ds * s, dR @ R, ds * t @ dR.T + dt
        if k % 10 == 0 or k == iters - 1:
            print(f"ICP {k}: medelavstånd {d[keep].mean() * 1000:.1f} mm, skala {s:.4f}")
    return s, R, t


def emission(o, color_from_texture, path_name):
    mats = []
    for slot in o.material_slots:
        mat = bpy.data.materials.new(path_name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        if color_from_texture:
            # RealityScans textur direkt (FBX-exporten bar inte med den)
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = bpy.data.images.load(str(D / "huvud_u1_v1_diffuse.png"), check_existing=True)
            nt.links.new(t.outputs["Color"], em.inputs["Color"])
        else:
            em.inputs["Color"].default_value = (1, 1, 1, 1)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        mats.append(mat)
    for slot, mat in zip(o.material_slots, mats):
        slot.material = mat


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mh_objs = importera(B / "SKM_MHC_Robin_FaceMesh.fbx")
    mh, hidx = huvudnat(mh_objs)
    scan = [o for o in importera(D / "huvud_ue.fbx") if o.type == "MESH"][0]
    for o in mh_objs:
        if o.type == "ARMATURE":
            # ta bort skelettet men behåll vilopositionen
            for c in mh.modifiers:
                if c.type == "ARMATURE":
                    mh.modifiers.remove(c)
    bpy.context.view_layer.update()

    # MetaHuman-huvudets hörn (bara huvudmaterialet) och skanningens hörn
    hv = {v for p in mh.data.polygons if p.material_index == hidx for v in p.vertices}
    hsel = np.array(sorted(hv))
    mhv = varldspunkter(mh, hsel)
    sv = varldspunkter(scan)
    print(f"MH-huvud {len(mhv)} hörn, mitt {mhv.mean(0)}, storlek {np.ptp(mhv, 0)}")
    print(f"skanning {len(sv)} hörn, mitt {sv.mean(0)}, storlek {np.ptp(sv, 0)}")
    # start från ögonen: skanningens pupiller ligger på x = ±3,15 cm, z = 1,65 m (forbered_huvud.py);
    # MetaHumans ögon = ögonglobernas främsta punkter (materialen MI_EyeL/MI_EyeR)
    names = [s.material.name if s.material else "" for s in mh.material_slots]
    allv = varldspunkter(mh)
    def ogonfront(tag):
        mi = next(i for i, n in enumerate(names) if tag in n)
        vs = sorted({v for p in mh.data.polygons if p.material_index == mi for v in p.vertices})
        pts = allv[vs]
        c = pts.mean(0)
        return pts[np.argmin(pts[:, 1])] * 0 + np.array([c[0], pts[:, 1].min(), c[2]])
    mL, mR = ogonfront("EyeL"), ogonfront("EyeR")
    def skanfront(x):
        m = (np.abs(sv[:, 0] - x) < 0.006) & (np.abs(sv[:, 2] - 1.65) < 0.006)
        return np.array([x, sv[m, 1].min(), 1.65])
    sA, sB = skanfront(-0.0315), skanfront(0.0315)
    mA, mB = (mL, mR) if mL[0] < mR[0] else (mR, mL)
    s0 = np.linalg.norm(mB - mA) / np.linalg.norm(sB - sA)
    t0 = (mA + mB) / 2 - s0 * (sA + sB) / 2
    print(f"ögon MH {mA} {mB}, skanning {sA} {sB}, startskala {s0:.3f}")
    sv0 = s0 * sv + t0
    mitt = (mA + mB) / 2
    # ICP bara på ansiktet: MH-hörn inom 11 cm från ögonmitten och framför öronen; skanningens motsvarande del
    mface = mhv[(np.linalg.norm(mhv - mitt, axis=1) < 0.11) & (mhv[:, 1] < mitt[1] + 0.03)]
    sface = np.where((np.linalg.norm(sv0 - mitt, axis=1) < 0.10) & (sv0[:, 1] < mitt[1] + 0.025))[0]
    rng = np.random.default_rng(0)
    idx = rng.choice(sface, size=min(6000, len(sface)), replace=False)
    s, R, t = icp(sv0[idx], mface)
    M = np.eye(4)
    M[:3, :3] = s * R @ (s0 * np.eye(3))
    M[:3, 3] = s * R @ t0 + t
    scan.matrix_world = mathutils.Matrix(M.tolist()) @ scan.matrix_world
    bpy.context.view_layer.update()

    # bakmål: ny bild i huvudmaterialet
    img = bpy.data.images.new("skanning_bc", RES, RES, alpha=False)
    mat = mh.material_slots[hidx].material
    mat.use_nodes = True
    n = mat.node_tree.nodes.new("ShaderNodeTexImage")
    n.image = img
    mat.node_tree.nodes.active = n
    # bara huvudmaterialet ska bakas: ta bort övriga ytor (ögon, tänder, fransar) ur en kopia
    bm = bmesh.new()
    bm.from_mesh(mh.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index != hidx], context="FACES")
    # normalerna utåt (speglingen UE -> FBX -> Blender kan vända dem); kontrollera mot huvudets mitt
    bm.normal_update()
    c = sum((v.co for v in bm.verts), mathutils.Vector()) / len(bm.verts)
    ut = sum((f.normal.dot(f.calc_center_median() - c) > 0) for f in bm.faces) / len(bm.faces)
    print(f"andel normaler utåt {ut:.2f}")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    ut = sum((f.normal.dot(f.calc_center_median() - c) > 0) for f in bm.faces) / len(bm.faces)
    print(f"efter omräkning: andel utåt {ut:.2f}")
    if ut < 0.5:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    # per yta: ansiktets framsida ska peka bort från en punkt mitt i huvudet (öppna nät ger blandade varv)
    inre = c + mathutils.Vector((0, 0.04, 0)) if False else c
    vand = [f for f in bm.faces if f.normal.dot(f.calc_center_median() - inre) < 0]
    for f in vand:
        f.normal_flip()
    bm.normal_update()
    print(f"vände {len(vand)} av {len(bm.faces)} ytor")
    bm.to_mesh(mh.data)
    bm.free()
    # samma kontroll för skanningen
    bs = bmesh.new()
    bs.from_mesh(scan.data)
    bs.normal_update()
    c = sum((v.co for v in bs.verts), mathutils.Vector()) / len(bs.verts)
    ut2 = sum((f.normal.dot(f.calc_center_median() - c) > 0) for f in bs.faces) / len(bs.faces)
    print(f"skanning: andel normaler utåt {ut2:.2f}")
    vs = [f for f in bs.faces if f.normal.dot(f.calc_center_median() - c) < 0]
    for f in vs:
        f.normal_flip()
    bs.normal_update()
    print(f"skanning: vände {len(vs)} ytor")
    bs.to_mesh(scan.data)
    bs.free()

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    sc.cycles.samples = 4
    bk = sc.render.bake
    bk.use_selected_to_active = True
    bk.cage_extrusion = 0.02
    bk.max_ray_distance = 0.0  # obegränsat från buren
    bk.margin = 8

    def baka(namn, fran_textur):
        emission(scan, fran_textur, namn)
        bpy.ops.object.select_all(action="DESELECT")
        scan.select_set(True)
        mh.select_set(True)
        bpy.context.view_layer.objects.active = mh
        bpy.ops.object.bake(type="EMIT")
        img.filepath_raw = str(B / f"{namn}.png")
        img.file_format = "PNG"
        img.save()
        print("bakat", namn)

    # kontrollbild: skanningen och MetaHuman framifrån och från sidan
    bpy.ops.wm.save_as_mainfile(filepath=str(B / "bakning.blend"))
    for namn, rot, pos in (("fram", (1.5708, 0, 0), (0, -1.0, 0)), ("sida", (1.5708, 0, 1.5708), (1.0, 0, 0))):
        cam = bpy.data.objects.new("k" + namn, bpy.data.cameras.new("k" + namn))
        sc.collection.objects.link(cam)
        c = np.array(mhv.mean(0))
        cam.location = (c[0] + pos[0], c[1] + pos[1], c[2])
        cam.rotation_euler = rot
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = 0.45
        sc.camera = cam
        sc.render.engine = "BLENDER_WORKBENCH"
        sc.display.shading.color_type = "OBJECT"
        mh.color = (1, 0.2, 0.2, 1)
        scan.color = (0.2, 0.6, 1, 0.6)
        sc.render.resolution_x = sc.render.resolution_y = 600
        sc.render.filepath = str(B / f"kontroll_{namn}.png")
        bpy.ops.render.render(write_still=True)
    sc.render.engine = "CYCLES"
    baka("skanning_bc", True)
    img.pixels[:] = [0.0] * (RES * RES * 4)
    bk.margin = 0
    baka("skanning_mask", False)
    print("KLART")


main()
