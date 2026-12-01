"""Förbereder fotogrammetrihuvudet (RealityScan, huvud.obj) för Mesh to MetaHuman i Unreal Engine. Körs i Blender:

  "C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe" -b --python twin\\metahuman\\forbered_huvud.py -- steg1
  brain\\.venv\\Scripts\\python.exe twin\\metahuman\\mat_ogon.py        (ögonavstånd -> skala)
  "C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe" -b --python twin\\metahuman\\forbered_huvud.py -- steg2

steg1: städar (långa spikiga trianglar bort, största sammanhängande delen), vänder ansiktet mot -Y med +Z upp och
renderar ett ortografiskt porträtt rakt framifrån (för att mäta ögonavståndet).
steg2: skalar till centimeter (pupillavstånd 6,3 cm), lägger ögonen på 165 cm höjd, renderar porträttet med en kamera
som motsvarar UE-kameran (plats 0,45,165 cm, blick mot -Y, horisontell FOV 40°) och skriver hörnen i UE:s
koordinater (cm, vänsterhänt: y speglas, trianglarnas varv vänds) till huvud_ue.json.

Blender (högerhänt, meter) -> UE (vänsterhänt, cm): (x, y, z) -> (100x, -100y, 100z). Ansiktet mot -Y i Blender =
mot +Y i UE, där MetaHuman-kameran tittar mot -Y.
"""
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils

D = Path(r"C:\Users\robin\Documents\robin\twin\private\metahuman")
STEG = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "steg1"
IPD_CM = 6.3
OGON_HOJD = 1.65
UE_KAMERA = (0.0, -0.45, 1.65)  # Blender-meter, motsvarar UE (0, 45, 165) cm
FOV = 40.0
RES = 1024


def ladda():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(D / "huvud.obj"))
    ob = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    return ob


def stada(ob):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    langd = sorted(e.calc_length() for e in bm.edges)
    median = langd[len(langd) // 2]
    # spikarna längs kanten är långa, smala trianglar där fotogrammetrin saknade data
    bort = [f for f in bm.faces if max(e.calc_length() for e in f.edges) > 4 * median]
    bmesh.ops.delete(bm, geom=bort, context="FACES")
    # största sammanhängande delen
    sett, delar = set(), []
    for f in bm.faces:
        if f.index in sett:
            continue
        stack, del_ = [f], []
        sett.add(f.index)
        while stack:
            g = stack.pop()
            del_.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in sett:
                        sett.add(h.index)
                        stack.append(h)
        delar.append(del_)
    delar.sort(key=len, reverse=True)
    for del_ in delar[1:]:
        bmesh.ops.delete(bm, geom=del_, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(ob.data)
    bm.free()
    print(f"städat: {len(bort)} spikiga trianglar, {len(delar) - 1} lösa delar bort")


def platt_material(ob):
    # textur som emission: jämn belysning, bäst för ansiktslandmärkena
    for mat in ob.data.materials:
        mat.use_backface_culling = True  # aldrig insidan av skalet (ihåligt ansikte ser ut som ett riktigt)
        nt = mat.node_tree
        tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
        if tex is None:
            continue
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        em = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])


def kamera(sc, loc, ortho=None):
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.location = loc
    cam.rotation_euler = (math.radians(90), 0, 0)  # tittar mot +Y, +Z upp
    if ortho:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = ortho
    else:
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.angle = math.radians(FOV)
    cam.data.clip_end = 1000
    return cam


def rendera(sc, path):
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.color = (0.5, 0.5, 0.5)
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def steg1():
    ob = ladda()
    stada(ob)
    # importen ger ansiktet mot +Z och huvudet upp längs +Y; vrid 90° runt X: ansiktet mot -Y, upp +Z
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)  # importens egen axelrotation först
    ob.rotation_euler = (math.radians(90), 0, 0)
    bpy.ops.object.transform_apply(rotation=True)
    ob.rotation_euler = (0, math.radians(180), 0)  # annars upp och ner
    bpy.ops.object.transform_apply(rotation=True)
    # ansiktet pekade då mot +Y (porträttet visade insidan av skalet, en inåtbuktande spegelvänd mask)
    ob.rotation_euler = (0, 0, math.radians(180))
    bpy.ops.object.transform_apply(rotation=True)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    ob.location = (0, 0, 0)
    bpy.ops.object.transform_apply(location=True)
    platt_material(ob)
    s = max(ob.dimensions) * 1.1
    sc = bpy.context.scene
    kamera(sc, (0, -s * 3, 0), ortho=s)
    rendera(sc, D / "ortho_fram.png")
    json.dump({"ortho_scale": s, "res": RES}, open(D / "ortho_fram.json", "w"))
    bpy.ops.wm.save_as_mainfile(filepath=str(D / "huvud_steg1.blend"))
    print("KLART steg1", tuple(ob.dimensions))


def steg2():
    bpy.ops.wm.open_mainfile(filepath=str(D / "huvud_steg1.blend"))
    ob = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    m = json.load(open(D / "ortho_matt.json"))
    # pixlar -> blenderenheter i ortobilden (kameran i origo i x/z, bilden täcker ortho_scale)
    upp = m["ortho_scale"] / m["res"]
    ipd = m["ipd_px"] * upp
    skala = (IPD_CM / 100) / ipd
    ogon_x = (m["mitt_px"][0] - m["res"] / 2) * upp
    ogon_z = (m["res"] / 2 - m["mitt_px"][1]) * upp
    ob.location = (-ogon_x, 0, -ogon_z)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.transform_apply(location=True)
    ob.scale = (skala, skala, skala)
    bpy.ops.object.transform_apply(scale=True)
    # ögonen på 165 cm; huvudets djup så att ansiktets främsta punkt ligger ~10 cm framför origo
    # ansiktets främsta punkt = nästippen (min y nära mittlinjen i ögonhöjd och nedåt)
    fram = min(v.co.y for v in ob.data.vertices if abs(v.co.x) < 0.02 and -0.08 < v.co.z < 0.0)
    ob.location = (0, -0.10 - fram, OGON_HOJD)
    bpy.ops.object.transform_apply(location=True)
    sc = bpy.context.scene
    for o in [o for o in sc.objects if o.type == "CAMERA"]:
        bpy.data.objects.remove(o)
    kamera(sc, UE_KAMERA)
    rendera(sc, D / "portratt_ue.png")
    verts = [(100 * v.co.x, -100 * v.co.y, 100 * v.co.z) for v in ob.data.vertices]
    tris = []
    for p in ob.data.polygons:
        idx = list(p.vertices)
        for i in range(1, len(idx) - 1):
            tris += [idx[0], idx[i + 1], idx[i]]  # speglingen vänder varvet
    json.dump({"verts": verts, "tris": tris, "kamera_cm": [0, 45, 165], "yaw": -90, "fov": FOV, "res": RES},
              open(D / "huvud_ue.json", "w"))
    bpy.ops.export_scene.fbx(filepath=str(D / "huvud_ue.fbx"), use_selection=False, path_mode="COPY", embed_textures=True)
    dims = [d * 100 for d in ob.dimensions]
    print(f"KLART steg2 skala {skala:.4f}, mått {dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} cm, "
          f"{len(verts)} hörn, {len(tris) // 3} trianglar")


{"steg1": steg1, "steg2": steg2}[STEG]()
