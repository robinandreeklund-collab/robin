"""MetaHuman-provet, steg 3: renderar nivåsekvenserna (ue_animera.py) till bildrutor med Movie Render Queue, i
samma 3:4-format som MuseTalk-banken (1080x1440, ögonen på ~36 % höjd). Ljudet läggs på efteråt med ffmpeg
(twin/eval/metahuman_klipp.py). Allt lokalt.

  UnrealEditor.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -ExecutePythonScript=twin\\metahuman\\ue_rendera.py --stang [--klipp 01_hej]

Skapar en ljussatt nivå (/Game/Robin/L_Prov) första gången, mäter var MetaHumanens huvud hamnar och lägger en
filmkamera framför ansiktet i varje sekvens.
"""
import os

import unreal

D = r"C:\Users\robin\Documents\robin\twin\private\metahuman\render"
PAKET = "/Game/Robin"
BP = f"{PAKET}/Unpacked/MHC_Robin/BP_MHC_Robin"
NIVA = f"{PAKET}/L_Prov"
W, H = 1080, 1440
FOKAL = 85.0  # mm, porträttobjektiv
cmd = unreal.SystemLibrary.get_command_line()
BARA = cmd.split("--klipp ")[1].split()[0] if "--klipp " in cmd else None
les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)


def log(s):
    unreal.log(f"ROBIN {s}")


def niva():
    if unreal.EditorAssetLibrary.does_asset_exist(NIVA):
        les.load_level(NIVA)
        return
    les.new_level_from_template(NIVA, "/Engine/Maps/Templates/Template_Default")
    les.save_current_level()


def huvud():
    """Var hamnar ögonen och åt vilket håll tittar ansiktet? Placera blueprinten tillfälligt och läs benen."""
    cls = unreal.load_asset(BP).generated_class()
    a = eas.spawn_actor_from_class(cls, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    face = next((c for c in a.get_components_by_class(unreal.SkeletalMeshComponent) if c.get_name() == "Face"), None)
    names = [str(n) for n in face.get_all_socket_names()]
    def p(n):
        return face.get_socket_location(n)
    ogon = [n for n in names if "EyeParallel" in n or n in ("FACIAL_L_Eye", "FACIAL_R_Eye")]
    le = p("FACIAL_L_Eye") if "FACIAL_L_Eye" in names else p(ogon[0])
    re_ = p("FACIAL_R_Eye") if "FACIAL_R_Eye" in names else p(ogon[-1])
    mitt = (le + re_) * 0.5
    nos = next((n for n in names if "NoseTip" in n), None)
    huv = p("head") if "head" in names else mitt
    fram = (p(nos) - huv) if nos else unreal.Vector(0, 1, 0)
    fram.z = 0
    fram = fram.normal()
    eas.destroy_actor(a)
    log(f"ögon {mitt}, ögonavstånd {(le - re_).length():.1f} cm, framåt {fram}, huvud {huv}")
    return mitt, fram


def nollstall(seq):
    """Exporten flyttar och vrider MetaHumanen (huvudets läge i ljudlösningen); nolla så att kameran mätt vid origo stämmer."""
    for b in seq.get_spawnables():
        for tr in b.find_tracks_by_exact_type(unreal.MovieScene3DTransformTrack):
            for sec in tr.get_sections():
                for c in sec.get_all_channels():
                    if not c.get_name().startswith("Scale"):
                        c.set_default(0.0)


def kamera(seq, mitt, fram):
    """Filmkamera i nivån framför ansiktet: bildhöjd ~55 cm (huvud och axlar), ögonen på 36 % från bildens överkant."""
    hojd, sensor_h = 55.0, 24.0
    avst = FOKAL * hojd / sensor_h
    z = mitt.z - (0.5 - 0.36) * hojd
    loc = unreal.Vector(mitt.x + fram.x * avst, mitt.y + fram.y * avst, z)
    yaw = unreal.MathLibrary.find_look_at_rotation(loc, unreal.Vector(mitt.x, mitt.y, z)).yaw
    namn = "RobinKamera"
    cam = next((x for x in eas.get_all_level_actors() if x.get_actor_label() == namn), None)
    if cam is None:
        cam = eas.spawn_actor_from_class(unreal.CineCameraActor, loc, unreal.Rotator(0, 0, yaw))
        cam.set_actor_label(namn)
    cam.set_actor_location_and_rotation(loc, unreal.Rotator(pitch=0, yaw=yaw, roll=0), False, False)
    cc = cam.get_cine_camera_component()
    fb = cc.filmback
    fb.sensor_width = sensor_h * W / H
    fb.sensor_height = sensor_h
    cc.filmback = fb
    cc.current_focal_length = FOKAL
    fs = cc.focus_settings
    fs.focus_method = unreal.CameraFocusMethod.MANUAL
    fs.manual_focus_distance = avst
    cc.focus_settings = fs
    cc.current_aperture = 5.6
    les.save_current_level()
    if seq.find_tracks_by_type(unreal.MovieSceneCameraCutTrack):
        log(f"kamera flyttad {loc} yaw {yaw:.1f}")
        return
    b = seq.add_possessable(cam)
    cut = seq.add_track(unreal.MovieSceneCameraCutTrack)
    cs = cut.add_section()
    cs.set_range(seq.get_playback_start(), seq.get_playback_end())
    cs.set_camera_binding_id(seq.get_binding_id(b))
    log(f"kamera {loc} yaw {yaw:.1f}, avstånd {avst:.0f} cm")

def jobb(queue, seq_path, namn):
    j = queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
    j.sequence = unreal.SoftObjectPath(seq_path)
    j.map = unreal.SoftObjectPath(NIVA)
    j.job_name = namn
    cfg = j.get_configuration()
    out = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
    out.output_directory = unreal.DirectoryPath(os.path.join(D, namn))
    out.output_resolution = unreal.IntPoint(W, H)
    out.file_name_format = "{frame_number}"
    out.zero_pad_frame_numbers = 5
    out.override_existing_output = True
    cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
    cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)
    aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
    aa.spatial_sample_count = 8
    aa.temporal_sample_count = 1
    aa.override_anti_aliasing = True
    aa.anti_aliasing_method = unreal.AntiAliasingMethod.AAM_NONE
    aa.engine_warm_up_count = 32
    aa.render_warm_up_count = 32
    cfg.find_or_add_setting_by_class(unreal.MoviePipelineWaveOutput)
    return j


def main():
    niva()
    mitt, fram = huvud()
    qs = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    queue = qs.get_queue()
    for j in list(queue.get_jobs()):
        queue.delete_job(j)
    for a in unreal.EditorAssetLibrary.list_assets(f"{PAKET}/Sekvenser"):
        namn = os.path.basename(a).split(".")[0].replace("LS_", "")
        if BARA and BARA != namn:
            continue
        seq = unreal.load_asset(a)
        nollstall(seq)
        unreal.EditorAssetLibrary.save_loaded_asset(seq)
        if True:
            kamera(seq, mitt, fram)
            unreal.EditorAssetLibrary.save_loaded_asset(seq)
        fps = seq.get_display_rate()
        log(f"{namn}: {fps.numerator}/{fps.denominator} fps, bildrutor {seq.get_playback_start()}..{seq.get_playback_end()}")
        jobb(queue, a.split(".")[0], namn)
    ex = qs.render_queue_with_executor(unreal.MoviePipelineNewProcessExecutor)

    def klar(executor, ok):
        log(f"RENDER KLAR ok={ok}")
        if "--stang" in cmd:
            unreal.SystemLibrary.quit_editor()

    ex.on_executor_finished_delegate.add_callable_unique(klar)
    globals()["_ex"] = ex  # håll referensen vid liv


if "-game" in cmd or "-MRQInstance" in cmd:  # renderprocessen ärver kommandoraden
    pass
else:
  try:
    main()
  except Exception as e:
    unreal.log_error(f"ROBIN FEL {e}")
    if "--stang" in cmd:
        unreal.SystemLibrary.quit_editor()
