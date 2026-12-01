"""Justerar hårfärgen på MHC_Robins grooms (hår, ögonbryn, mustasch, skägg), importerar om hudtexturen
(bake/robin_bc.png), bygger om och kopplar hudtexturen till ansiktsmaterialet. I hela editorn:

  UnrealEditor.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -ExecutePythonScript=twin\\metahuman\\ue_har.py --stang
"""
import os

import unreal

CHAR = "/Game/Robin/MHC_Robin"
B = r"C:\Users\robin\Documents\robin\twin\private\metahuman\bake"
FARG = {"Melanin": 0.30, "Redness": 0.12, "Lightness": 0.0, "SaltAndPepper": 0.08}
cmd = unreal.SystemLibrary.get_command_line()
sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)


def log(s):
    unreal.log(f"ROBIN {s}")


def main():
    t = unreal.AssetImportTask()
    t.filename = os.path.join(B, "robin_bc.png")
    t.destination_path = "/Game/Robin/Hud"
    t.destination_name = "T_Robin_Face_BC"
    t.automated = t.replace_existing = t.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    c = unreal.load_asset(CHAR)
    col = c.internal_collection
    if not sub.try_add_object_to_edit(c):
        raise RuntimeError("kan inte redigera")
    try:
        sub.assemble_for_preview(character=c)
        n = 0
        paths = [unreal.MetaHumanPaletteItemPath(item_key=k) for s in col.get_slot_names() for k in col.get_item_keys_for_slot(s)]
        log(f"platser {[str(s) for s in col.get_slot_names()]}, {len(paths)} föremål")
        for path in paths:
            ps = col.default_instance.get_instance_parameters(item_path=path)
            log(f"{path}: {[str(p.name) for p in ps]}")
            for p in ps:
                if str(p.name) in FARG:
                    p.set_float(value=FARG[str(p.name)])
                    n += 1
        log(f"hårparametrar satta: {n}")
        unreal.EditorAssetLibrary.save_asset(CHAR, only_if_is_dirty=False)
        bp = unreal.MetaHumanCharacterEditorBuildParameters()
        bp.pipeline_type = unreal.MetaHumanDefaultPipelineType.CINEMATIC
        sub.build_meta_human(c, bp)
        log("byggd")
    finally:
        sub.remove_object_to_edit(c)
    M = "/Game/Robin/Unpacked/MHC_Robin/Face/Materials/"
    tex = unreal.load_asset("/Game/Robin/Hud/T_Robin_Face_BC")
    for n in ("MI_Face_Skin_Baked_LOD0", "MI_Face_Skin_Baked_LOD2", "MI_Face_Skin_Baked_LOD5to7"):
        mi = unreal.load_asset(M + n)
        unreal.MaterialEditingLibrary.set_material_instance_texture_parameter_value(mi, "Basecolor Baked", tex)
        unreal.MaterialEditingLibrary.update_material_instance(mi)
        unreal.EditorAssetLibrary.save_loaded_asset(mi)
    unreal.EditorAssetLibrary.save_directory("/Game/Robin")
    log("KLART")


try:
    main()
except Exception as e:
    unreal.log_error(f"ROBIN FEL {e}")
finally:
    if "--stang" in cmd:
        unreal.SystemLibrary.quit_editor()
