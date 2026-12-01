"""Renderar granskningsbilder av MetaHuman-karaktären (MHC_Robin) från samma vinklar som skanningen, i Unreal:

  UnrealEditor.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -ExecutePythonScript=twin\\metahuman\\ue_bilder.py

Öppnar karaktärseditorn (krävs för förhandsvisningsaktören), placerar aktören i nivån, ställer nivåkameran och tar
HighResShot efter några bildrutor. Bilderna hamnar i twin/private/metahuman/mh_<vy>.png. Stänger editorn efteråt.
"""
import glob
import os
import shutil

import unreal

D = r"C:\Users\robin\Documents\robin\twin\private\metahuman"
SHOTS_DIR = unreal.Paths.convert_relative_path_to_full(unreal.Paths.screen_shot_dir())
VYER = [("fram", unreal.Vector(0, 45, 165), unreal.Rotator(pitch=0, yaw=-90, roll=0)),
        ("snett", unreal.Vector(32, 32, 165), unreal.Rotator(pitch=0, yaw=-135, roll=0)),
        ("sida", unreal.Vector(45, 0, 165), unreal.Rotator(pitch=0, yaw=180, roll=0))]

c = unreal.load_asset("/Game/Robin/MHC_Robin")
unreal.get_editor_subsystem(unreal.AssetEditorSubsystem).open_editor_for_assets(assets=[c])
sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
ues = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
state = {"t": 0.0, "steg": 0, "fore": set()}
START, PER = 45.0, 12.0  # sekunder: laddning/shaders först, sedan en vy per PER sekunder


def pngs():
    return set(glob.glob(os.path.join(SHOTS_DIR, "**", "*.png"), recursive=True))


def tick(dt):
    state["t"] += dt
    state["n"] = state.get("n", 0) + 1
    if state["n"] <= 5 or state["n"] % 200 == 0:
        unreal.log(f"ROBIN tick {state['n']} dt={dt:.3f} t={state['t']:.1f} steg={state['steg']}")
    t, s = state["t"], state["steg"]
    if s == 0 and t > 10:
        unreal.log(f"ROBIN aktör {sub.spawn_meta_human_actor(character=c)}")
        state["fore"] = pngs()
        state["steg"] = 1
        return
    if s == 0:
        return
    i, fas = divmod(t - START, PER) if t >= START else (-1, 0)
    i = int(i)
    if i < 0:
        return
    if i < len(VYER) and s == 1 + 3 * i:
        _, loc, rot = VYER[i]
        ues.set_level_viewport_camera_info(loc, rot)
        state["steg"] += 1
    elif i < len(VYER) and s == 2 + 3 * i and fas > 5:
        unreal.SystemLibrary.execute_console_command(None, "HighResShot 1024x1024")
        state["steg"] += 1
    elif s == 3 + 3 * i and fas > 0 or (i >= len(VYER) and s == 3 * len(VYER)):
        k = (s - 3) // 3
        nya = pngs() - state["fore"]
        for n in nya:
            shutil.copy(n, os.path.join(D, f"mh_{VYER[k][0]}.png"))
            state["fore"].add(n)
        unreal.log(f"ROBIN bild {VYER[k][0]}: {len(nya)}")
        state["steg"] += 1
        if k == len(VYER) - 1:
            unreal.unregister_slate_post_tick_callback(handle)
            unreal.log("ROBIN avslutar"); unreal.SystemLibrary.quit_editor()


handle = unreal.register_slate_post_tick_callback(tick)