"""Kopplar Robins hudtextur (T_Robin_Face_BC, ue_hud.py --satt) direkt till den byggda MetaHumanens ansiktsmaterial
("Basecolor Baked" i MI_Face_Skin_Baked_*). Cinematic-bygget bakar annars in en platshållare. Måste köras efter
varje bygge. Fungerar i kommandoradsläge:

  UnrealEditor-Cmd.exe twin\\private\\metahuman\\ue\\RobinMH\\RobinMH.uproject -run=pythonscript -script=twin\\metahuman\\ue_satt_hud.py -unattended -nullrhi
"""
import unreal

M = "/Game/Robin/Unpacked/MHC_Robin/Face/Materials/"
tex = unreal.load_asset("/Game/Robin/Hud/T_Robin_Face_BC")
for n in ("MI_Face_Skin_Baked_LOD0", "MI_Face_Skin_Baked_LOD2", "MI_Face_Skin_Baked_LOD5to7"):
    mi = unreal.load_asset(M + n)
    ok = unreal.MaterialEditingLibrary.set_material_instance_texture_parameter_value(mi, "Basecolor Baked", tex)
    unreal.MaterialEditingLibrary.update_material_instance(mi)
    unreal.EditorAssetLibrary.save_loaded_asset(mi)
    unreal.log(f"ROBIN {n}: {ok}")

# hårfärg: ljust askbrunt (Robin) i alla byggda groom-material
HAR = {"hairMelanin": 0.52, "hairRedness": 0.14, "WhiteAmount": 0.04}
SKAGG = {"hairMelanin": 0.66, "hairRedness": 0.16, "WhiteAmount": 0.06}
for a in unreal.EditorAssetLibrary.list_assets("/Game/Robin/Unpacked/MHC_Robin/Grooms"):
    mi = unreal.load_asset(a)
    if not isinstance(mi, unreal.MaterialInstanceConstant):
        continue
    farg = HAR if "Hair_S_" in a else SKAGG  # skägg, mustasch och ögonbryn mörkare än håret
    satta = [k for k, v in farg.items() if unreal.MaterialEditingLibrary.set_material_instance_scalar_parameter_value(mi, k, v) is not False]
    unreal.MaterialEditingLibrary.update_material_instance(mi)
    unreal.EditorAssetLibrary.save_loaded_asset(mi)
    unreal.log(f"ROBIN hår {mi.get_name()}: {satta}")
