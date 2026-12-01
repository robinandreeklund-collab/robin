"""Robins riktiga hud på MetaHuman-ansiktet, i Unreal (hela editorn):

  --exportera  skriver karaktärens syntetiska ansiktsfärg (BASECOLOR) till bake/syntes_BASECOLOR.png
  --satt       importerar bake/robin_bc.png (hud_komposit.py) och sätter den som ansiktets färgtextur
               (texture_material_overrides), bygger om MetaHumanen

  UnrealEditor.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -ExecutePythonScript=twin\\metahuman\\ue_hud.py --stang --exportera
"""
import os

import unreal

B = r"C:\Users\robin\Documents\robin\twin\private\metahuman\bake"
CHAR = "/Game/Robin/MHC_Robin"
cmd = unreal.SystemLibrary.get_command_line()
sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)


def log(s):
    unreal.log(f"ROBIN {s}")


def exportera(c):
    texs = c.get_editor_property("synthesized_face_textures")
    log(f"syntetiska: {[str(k) for k in texs.keys()]}")
    for typ, tex in texs.items():
        if "BASECOLOR" not in str(typ) or "ANIMATED" in str(typ):
            continue
        t = unreal.AssetExportTask()
        t.object = tex
        t.filename = os.path.join(B, "syntes_BASECOLOR.png")
        t.automated = t.replace_identical = True
        t.prompt = False
        t.exporter = unreal.TextureExporterPNG()
        log(f"export {t.filename}: {unreal.Exporter.run_asset_export_task(t)}")


def satt(c):
    t = unreal.AssetImportTask()
    t.filename = os.path.join(B, "robin_bc.png")
    t.destination_path = "/Game/Robin/Hud"
    t.destination_name = "T_Robin_Face_BC"
    t.automated = t.replace_existing = t.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    tex = unreal.load_asset("/Game/Robin/Hud/T_Robin_Face_BC")
    tex.set_editor_property("srgb", True)
    tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_DEFAULT)
    unreal.EditorAssetLibrary.save_loaded_asset(tex)
    ss = c.get_editor_property("skin_settings")
    tm = ss.texture_material_overrides
    tm.enable_texture_overrides = True
    tm.inherit_ui_params_and_src_textures = True
    to = tm.texture_overrides
    face = dict(to.face)
    face[unreal.FaceTextureType.BASECOLOR] = tex
    to.face = face
    tm.texture_overrides = to
    ss.texture_material_overrides = tm
    sub.commit_skin_settings(c, ss)
    log("override satt")
    unreal.EditorAssetLibrary.save_asset(CHAR, only_if_is_dirty=False)
    bp = unreal.MetaHumanCharacterEditorBuildParameters()
    bp.pipeline_type = unreal.MetaHumanDefaultPipelineType.CINEMATIC
    sub.build_meta_human(c, bp)
    log("byggd")


def main():
    c = unreal.load_asset(CHAR)
    if not sub.try_add_object_to_edit(c):
        raise RuntimeError("kan inte redigera")
    try:
        if "--exportera" in cmd:
            exportera(c)
        if "--satt" in cmd:
            satt(c)
    finally:
        sub.remove_object_to_edit(c)
    unreal.EditorAssetLibrary.save_directory("/Game/Robin")
    log("KLART")


try:
    main()
except Exception as e:
    unreal.log_error(f"ROBIN FEL {e}")
finally:
    if "--stang" in cmd:
        unreal.SystemLibrary.quit_editor()
