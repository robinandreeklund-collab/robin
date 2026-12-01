"""Robins utseende på MetaHuman-karaktären (MHC_Robin) efter passningen (ue_passa.py), i Unreal:

  hud (ton, ansiktstextur), ögon (blågrå), hår/ögonbryn/mustasch/hakskägg, riggning (Epics tjänst; skickar
  ansiktsformen, inga bilder), hudtexturer och bygge. Egna hudtexturen från skanningen läggs på av ue_hud.py.

  UnrealEditor.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -ExecutePythonScript=twin\\metahuman\\ue_utseende.py --stang [--ingen-rigg]
"""
import unreal

CHAR = "/Game/Robin/MHC_Robin"
G = "/MetaHumanCharacter/Optional/Grooms/Bindings/"
# Robin: kort, rufsigt ljusbrunt hår, mustasch och litet hakskägg, lätt skäggstubb, raka ögonbryn
GROOMS = {
    "Hair": G + "Hair/WI_Hair_S_Messy",
    "Eyebrows": G + "Eyebrows/WI_Eyebrows_M_Natural",
    "Mustache": G + "Mustaches/WI_Mustache_S_Full",
    "Beard": G + "Beards/WI_Goatee_M_Soulpatch",
}
HUD_U, HUD_V = 0.28, 0.52
HARFARG = 0.42  # melanin: ljusbrunt
cmd = unreal.SystemLibrary.get_command_line()
sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)


def log(s):
    unreal.log(f"ROBIN {s}")


def main():
    c = unreal.load_asset(CHAR)
    col = c.internal_collection
    nycklar = {}
    for slot, path in GROOMS.items():
        wi = unreal.load_asset(path)
        if wi is None:
            log(f"saknas {path}")
            continue
        try:
            key = col.try_add_item_from_wardrobe_item(slot, wi)
            col.default_instance.try_add_slot_selection(unreal.MetaHumanPipelineSlotSelection(slot_name=slot, selected_item=key))
            nycklar[slot] = key
            log(f"{slot}: {path.split('/')[-1]}")
        except Exception as e:
            log(f"{slot} gick inte: {e}")
    if not sub.try_add_object_to_edit(c):
        raise RuntimeError("kan inte redigera MHC_Robin")
    try:
        c.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
        sk = unreal.MetaHumanCharacterSkinProperties()
        sk.u, sk.v = HUD_U, HUD_V
        sk.face_texture_index = 0
        sk.body_texture_index = 0
        sk.roughness = 1.0
        sk.show_top_underwear = True
        ss = unreal.MetaHumanCharacterSkinSettings()
        ss.skin = sk
        sub.commit_skin_settings(c, ss)
        log("hud satt")
        es = c.get_editor_property("eyes_settings")
        for eye in (es.eye_left, es.eye_right):
            iris = eye.iris
            iris.primary_color_u = 0.58
            iris.primary_color_v = 0.55
            iris.secondary_color_u = 0.25
            iris.secondary_color_v = 0.45
            iris.global_saturation = 0.6
            eye.iris = iris
        es.eye_left, es.eye_right = es.eye_left, es.eye_right
        sub.commit_eyes_settings(c, es)
        log("ögon satta")
        sub.assemble_for_preview(character=c)
        for slot, key in nycklar.items():
            params = col.default_instance.get_instance_parameters(item_path=unreal.MetaHumanPaletteItemPath(item_key=key))
            for p in params:
                if p.name == "Melanin":
                    p.set_float(value=HARFARG)
                if p.name == "Redness":
                    p.set_float(value=0.25)
        if "--ingen-rigg" not in cmd:
            rp = unreal.MetaHumanCharacterAutoRiggingRequestParams()
            rp.blocking = True
            rp.report_progress = False
            rp.rig_type = next(getattr(unreal.MetaHumanRigType, n) for n in dir(unreal.MetaHumanRigType) if "BLEND" in n)
            sub.request_auto_rigging(c, rp)
            log("riggad")
        tp = unreal.MetaHumanCharacterTextureRequestParams()
        tp.blocking = True
        sub.request_texture_sources(c, tp)
        log(f"texturer: {len(c.get_editor_property('synthesized_face_textures'))} ansiktstexturer")
        unreal.EditorAssetLibrary.save_asset(CHAR, only_if_is_dirty=False)
        bp = unreal.MetaHumanCharacterEditorBuildParameters()
        bp.pipeline_type = unreal.MetaHumanDefaultPipelineType.CINEMATIC
        sub.build_meta_human(c, bp)
        log("byggd")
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
