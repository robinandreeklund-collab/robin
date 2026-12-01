"""Exporterar MetaHuman-ansiktet (skelettnätet i den byggda blueprinten, neutral pose) som FBX och karaktärens
syntetiska ansiktstexturer som PNG, för texturbakningen i Blender (baka_hud.py). Lokalt.

  UnrealEditor-Cmd.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -run=pythonscript
      -script=twin\\metahuman\\ue_exportera.py -unattended -nosplash
"""
import os

import unreal

D = r"C:\Users\robin\Documents\robin\twin\private\metahuman\bake"
os.makedirs(D, exist_ok=True)
out = []
for a in unreal.EditorAssetLibrary.list_assets("/Game/Robin/Unpacked/MHC_Robin", recursive=True):
    o = unreal.load_asset(a)
    out.append(f"{a} {type(o).__name__}")
    if isinstance(o, unreal.SkeletalMesh) and "face" in a.lower():
        t = unreal.AssetExportTask()
        t.object = o
        t.filename = os.path.join(D, o.get_name() + ".fbx")
        t.automated = t.replace_identical = True
        t.prompt = False
        t.exporter = unreal.SkeletalMeshExporterFBX()
        out.append(f"  export {t.filename}: {unreal.Exporter.run_asset_export_task(t)}")
c = unreal.load_asset("/Game/Robin/MHC_Robin")
for typ, tex in c.get_editor_property("synthesized_face_textures").items():
    t = unreal.AssetExportTask()
    t.object = tex
    t.filename = os.path.join(D, f"syntes_{str(typ).split('.')[-1]}.png")
    t.automated = t.replace_identical = True
    t.prompt = False
    t.exporter = unreal.TextureExporterPNG()
    out.append(f"  textur {typ} {tex.blueprint_get_size_x() if hasattr(tex, 'blueprint_get_size_x') else ''}: {unreal.Exporter.run_asset_export_task(t)}")
open(os.path.join(D, "export.txt"), "w", encoding="utf-8").write("\n".join(out))

if "--stang" in unreal.SystemLibrary.get_command_line():
    unreal.SystemLibrary.quit_editor()
