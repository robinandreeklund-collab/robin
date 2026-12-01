"""MetaHuman-provet, steg 2 (körs i hela Unreal-editorn efter Mesh to MetaHuman och riggning av MHC_Robin):

  1. bygger MetaHuman-blueprinten från MHC_Robin (Cinematic),
  2. importerar provklippen (twin/private/eval/ljud/*.wav, Robins klonade röst) som SoundWave,
  3. ljuddriven ansiktsanimation per klipp (MetaHuman Performance, lokalt),
  4. exporterar en nivåsekvens per klipp med MetaHuman, kamera och ljud.

  UnrealEditor.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -ExecutePythonScript=twin\\metahuman\\ue_animera.py --stang [--klipp 01_hej]

Renderingen görs efteråt av ue_rendera.py (Movie Render Queue). Allt lokalt.
"""
import glob
import os
import sys

import unreal

D = r"C:\Users\robin\Documents\robin\twin\private"
PAKET = "/Game/Robin"
CHAR = f"{PAKET}/MHC_Robin"
cmd = unreal.SystemLibrary.get_command_line()
BARA = cmd.split("--klipp ")[1].split()[0] if "--klipp " in cmd else None
at = unreal.AssetToolsHelpers.get_asset_tools()
sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)


def log(s):
    unreal.log(f"ROBIN {s}")


def bygg():
    if "--ingen-bygg" in cmd:  # behåll bygget (och hudtexturen/hårfärgen från ue_satt_hud.py)
        return "/Game/Robin/Unpacked/MHC_Robin/BP_MHC_Robin"
    c = unreal.load_asset(CHAR)
    if not sub.try_add_object_to_edit(c):
        raise RuntimeError("kan inte redigera MHC_Robin")
    try:
        # Epics hudtexturer för karaktären (hämtas från MetaHuman-tjänsten; inget av Robin skickas)
        tp = unreal.MetaHumanCharacterTextureRequestParams()
        for k in ("blocking", "b_blocking"):
            if hasattr(tp, k):
                setattr(tp, k, True)
        log(f"texturbegäran {tp}")
        sub.request_texture_sources(c, tp)
        sub.commit_skin_settings(c, c.get_editor_property("skin_settings")) if hasattr(c, "skin_settings") else None
        p = unreal.MetaHumanCharacterEditorBuildParameters()
        p.pipeline_type = unreal.MetaHumanDefaultPipelineType.CINEMATIC
        sub.build_meta_human(c, p)
    finally:
        sub.remove_object_to_edit(c)
    bps = [a for a in unreal.EditorAssetLibrary.list_assets("/Game", recursive=True)
           if os.path.basename(a).split(".")[0].startswith("BP_") and "Robin" in a]
    log(f"blueprints {bps}")
    return bps[0].split(".")[0] if bps else None


def importera(wav):
    t = unreal.AssetImportTask()
    t.filename = wav
    t.destination_path = f"{PAKET}/Ljud"
    t.automated = True
    t.replace_existing = True
    t.save = True
    at.import_asset_tasks([t])
    return f"{PAKET}/Ljud/{os.path.splitext(os.path.basename(wav))[0]}"


def animera(ljud, bp):
    namn = os.path.basename(ljud)
    perf = at.create_asset(asset_name=f"P_{namn}", package_path=f"{PAKET}/Perf", asset_class=unreal.MetaHumanPerformance,
                           factory=unreal.MetaHumanPerformanceFactoryNew())
    perf.set_editor_property("input_type", unreal.DataInputType.AUDIO)
    perf.set_editor_property("audio", unreal.load_asset(ljud))
    ov = unreal.AudioDrivenAnimationSolveOverrides()
    ov.mood = unreal.AudioDrivenAnimationMood.AUTO_DETECT
    ov.mood_intensity = 1.0
    perf.set_editor_property("audio_driven_animation_solve_overrides", ov)
    perf.set_editor_property("audio_driven_animation_output_controls", unreal.AudioDrivenAnimationOutputControls.FULL_FACE)
    perf.set_editor_property("head_movement_mode", unreal.PerformanceHeadMovementMode.CONTROL_RIG)
    perf.set_editor_property("generate_blinks", True)
    perf.set_blocking_processing(True)
    err = perf.start_pipeline()
    log(f"{namn}: pipeline {err}")
    s = unreal.MetaHumanPerformanceExportLevelSequenceSettings()
    s.show_export_dialog = False
    s.package_path = f"{PAKET}/Sekvenser"
    s.asset_name = f"LS_{namn}"
    s.export_video_track = False
    s.export_depth_track = False
    s.export_audio_track = True
    s.export_image_plane = False
    s.export_identity = False
    s.export_camera = False
    s.export_control_rig_track = True
    s.export_transform_track = False
    s.keep_frame_range = True
    s.target_meta_human_class = unreal.load_asset(bp)
    s.enable_meta_human_head_movement = True
    s.export_range = unreal.PerformanceExportRange.WHOLE_SEQUENCE
    ls = unreal.MetaHumanPerformanceExportUtils.export_level_sequence(performance=perf, export_settings=s)
    log(f"{namn}: sekvens {ls.get_path_name() if ls else None}")
    unreal.EditorAssetLibrary.save_directory(PAKET)


try:
    bp = bygg()
    if not bp:
        raise RuntimeError("bygget gav ingen blueprint")
    for wav in sorted(glob.glob(D + r"\eval\ljud\*.wav")):
        if (BARA and BARA not in wav) or unreal.EditorAssetLibrary.does_asset_exist(f"{PAKET}/Sekvenser/LS_{os.path.splitext(os.path.basename(wav))[0]}"):
            continue
        animera(importera(wav), bp)
    log("KLART")
except Exception as e:
    unreal.log_error(f"ROBIN FEL {e}")
finally:
    if "--stang" in cmd:
        unreal.SystemLibrary.quit_editor()
