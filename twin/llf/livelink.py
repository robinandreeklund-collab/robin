"""Tar emot Live Link Face:s ARKit-ström (Live Link över UDP, standardport 11111) och avkodar den.

Epic dokumenterar inte paketformatet officiellt. Formatet nedan följer community-omvänd ingenjörskonst
(t.ex. github.com/JimWest/PyLiveLinkFace) och kontrolleras med längden, så ett okänt paket ignoreras i
stället för att ge skräpdata:

  uint8   version (6)
  int32   längd på enhets-id, sedan enhets-id (utf-8)
  int32   längd på subjektnamn, sedan subjektnamn (utf-8)
  int32   bildnummer (frame number)
  float32 sub-frame
  int32   fps-täljare
  int32   fps-nämnare
  uint8   antal blendshapes (61)
  61 x float32 blendshape-värden
Allt big-endian.
"""
import struct

# De 52 ARKit-blendshapes + 9 huvud-/ögonrotationer, i den ordning LLF skickar dem.
NAMN = [
    "EyeBlinkLeft", "EyeLookDownLeft", "EyeLookInLeft", "EyeLookOutLeft", "EyeLookUpLeft", "EyeSquintLeft",
    "EyeWideLeft", "EyeBlinkRight", "EyeLookDownRight", "EyeLookInRight", "EyeLookOutRight", "EyeLookUpRight",
    "EyeSquintRight", "EyeWideRight", "JawForward", "JawRight", "JawLeft", "JawOpen", "MouthClose",
    "MouthFunnel", "MouthPucker", "MouthRight", "MouthLeft", "MouthSmileLeft", "MouthSmileRight",
    "MouthFrownLeft", "MouthFrownRight", "MouthDimpleLeft", "MouthDimpleRight", "MouthStretchLeft",
    "MouthStretchRight", "MouthRollLower", "MouthRollUpper", "MouthShrugLower", "MouthShrugUpper",
    "MouthPressLeft", "MouthPressRight", "MouthLowerDownLeft", "MouthLowerDownRight", "MouthUpperUpLeft",
    "MouthUpperUpRight", "BrowDownLeft", "BrowDownRight", "BrowInnerUp", "BrowOuterUpLeft",
    "BrowOuterUpRight", "CheekPuff", "CheekSquintLeft", "CheekSquintRight", "NoseSneerLeft",
    "NoseSneerRight", "TongueOut", "HeadYaw", "HeadPitch", "HeadRoll", "LeftEyeYaw", "LeftEyePitch",
    "LeftEyeRoll", "RightEyeYaw", "RightEyePitch", "RightEyeRoll",
]


def parse(buf: bytes):
    """-> dict(enhet, subjekt, bild, subbild, fps, varden[61]) eller None om paketet inte ser ut som LLF."""
    try:
        i = 0
        version = buf[i]; i += 1
        (n,) = struct.unpack_from(">i", buf, i); i += 4
        if not 0 <= n <= 256:
            return None
        enhet = buf[i:i + n].decode("utf-8", "replace"); i += n
        (n,) = struct.unpack_from(">i", buf, i); i += 4
        if not 0 <= n <= 256:
            return None
        subjekt = buf[i:i + n].decode("utf-8", "replace"); i += n
        bild, subbild, fps_t, fps_n = struct.unpack_from(">ifii", buf, i); i += 16
        antal = buf[i]; i += 1
        if antal != len(NAMN) or len(buf) < i + 4 * antal:
            return None
        varden = struct.unpack_from(f">{antal}f", buf, i)
        return {"version": version, "enhet": enhet, "subjekt": subjekt, "bild": bild, "subbild": subbild,
                "fps": fps_t / fps_n if fps_n else 0.0, "varden": list(varden)}
    except (IndexError, struct.error):
        return None


def build(subjekt="iPhone", enhet="test", bild=0, varden=None, fps=60) -> bytes:
    """Bygger ett paket i samma format (för test utan telefon)."""
    varden = varden or [0.0] * len(NAMN)
    e, s = enhet.encode(), subjekt.encode()
    return (bytes([6]) + struct.pack(">i", len(e)) + e + struct.pack(">i", len(s)) + s
            + struct.pack(">ifii", bild, 0.0, fps, 1) + bytes([len(varden)]) + struct.pack(f">{len(varden)}f", *varden))
