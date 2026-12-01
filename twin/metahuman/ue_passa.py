"""Mesh to MetaHuman i UE 5.8 (körs i Unreal): passar en ny MetaHuman Character mot Robins fotogrammetrihuvud.

Ingen import av modellen behövs: hörnen (redan i UE:s koordinater, cm) kommer från huvud_ue.json
(forbered_huvud.py). Landmärken spåras i porträttet portratt_ue.png, renderat med samma kamera som anges här.
Lokalt; inget skickas till Epic i det här steget.

  UnrealEditor.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -ExecutePythonScript=twin\\metahuman\\ue_passa.py --stang
  (hela editorn: passningen behöver Slate)
"""
import json

import unreal

D = r"C:\Users\robin\Documents\robin\twin\private\metahuman"
PAKET = "/Game/Robin"
NAMN = "MHC_Robin"

m = json.load(open(D + r"\huvud_ue.json"))
sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)

size, pixels = unreal.PromotedFrameUtils.get_promoted_frame_as_pixel_array_from_disk(D + r"\portratt_ue.png")
res = sub.track_face_landmarks_from_image(pixels, size.x, size.y)
if isinstance(res, tuple) and len(res) == 1:
    res = res[0]
if not res:
    raise RuntimeError("inga ansiktslandmärken i porträttet")
unreal.log(f"ROBIN landmärken: {len(res)} kurvor")

path = f"{PAKET}/{NAMN}"
if unreal.EditorAssetLibrary.does_asset_exist(path):
    unreal.EditorAssetLibrary.delete_asset(path)
character = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
    asset_name=NAMN, package_path=PAKET, asset_class=unreal.MetaHumanCharacter,
    factory=unreal.new_object(type=unreal.MetaHumanCharacterFactoryNew))
if not sub.try_add_object_to_edit(character):
    raise RuntimeError("kan inte redigera karaktären")
try:
    p = unreal.ConformTargetParams()
    tm = p.conform_target_mesh
    tm.target_parts_type = unreal.TargetPartsType.HEAD_ONLY
    tm.head_vertices = [unreal.Vector3f(*v) for v in m["verts"]]
    tm.head_vertex_indices = m["tris"]
    p.conform_target_mesh = tm
    p.auto_solve = True
    p.estimate_body_joints_from_mesh = False
    p.body_conform_solve_settings.pipeline_name = "head_only"
    vi = unreal.MinimalViewInfo()
    vi.location = unreal.Vector(*m["kamera_cm"])
    vi.rotation = unreal.Rotator(pitch=0.0, yaw=float(m["yaw"]), roll=0.0)
    vi.fov = float(m["fov"])
    vi.aspect_ratio = size.x / size.y
    vi.projection_mode = unreal.CameraProjectionMode.PERSPECTIVE
    p.curve_tracking_points = res
    p.camera_view_info = vi
    p.image_size = size
    key = unreal.MetaHumanCharacterTargetMeshKey()
    unreal.log("ROBIN passar ...")
    ok = sub.conform_to_target_meshes(character, key, p)
    unreal.log(f"ROBIN passning: {ok}")
    if not ok:
        raise RuntimeError("passningen misslyckades")
    sub.commit_face_state(character)
    ex = unreal.MetaHumanPosedDNAExportParams()
    ex.target_mesh_key = key
    ex.project_path = PAKET
    ex.external_path = D
    ex.asset_name = "Robin_Posed"
    ex.overwrite_existing_assets = True
    try:
        unreal.MetaHumanCharacterExportBlueprintLibrary.export_posed_dna(character, ex)
    except Exception as e:  # bara för granskning
        unreal.log_warning(f"ROBIN dna-export: {e}")
    unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)
    # för granskning: exportera de skelettnät exporten skapade (ansiktet) som FBX och jämför i Blender
    for a in unreal.EditorAssetLibrary.list_assets(PAKET, recursive=True):
        obj = unreal.load_asset(a)
        unreal.log(f"ROBIN tillgång {a} {type(obj).__name__}")
        if isinstance(obj, unreal.SkeletalMesh):
            t = unreal.AssetExportTask()
            t.object = obj
            t.filename = D + "\\mh_" + obj.get_name() + ".fbx"
            t.automated = True
            t.prompt = False
            t.replace_identical = True
            t.exporter = unreal.SkeletalMeshExporterFBX()
            unreal.log(f"ROBIN export {t.filename}: {unreal.Exporter.run_asset_export_task(t)}")
    unreal.EditorAssetLibrary.save_directory(PAKET)
    unreal.log(f"ROBIN KLART {path}")
finally:
    if sub.is_object_added_for_editing(character):
        sub.remove_object_to_edit(character)
    if "--stang" in unreal.SystemLibrary.get_command_line():
        unreal.SystemLibrary.quit_editor()
