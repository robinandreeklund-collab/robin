"""Skriver RealityScans kommandofil för 3D-huvudet: varje bild med sin mask (bara hår + ansikte), bildjustering,
3D-modell i normal kvalitet, förenkling, textur och export som OBJ (till Mesh to MetaHuman i Unreal Engine).

  brain\\.venv\\Scripts\\python.exe twin\\metahuman\\gor_rscmd.py
  "C:\\Users\\robin\\Epic Games\\RealityScan_2.2\\RealityScan.exe" -execRSCMD twin\\private\\metahuman\\huvud.rscmd
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "private" / "metahuman"
IMG = DIR / "bilder"


def main():
    lines = ["-newScene", '-set "appIncSubdirs=false"']
    imgs = sorted(IMG.glob("robin_*.jpg"))
    for i, p in enumerate(imgs):
        lines.append(f'-add "{p}"')
        lines.append(f'-setImageLayer {i} "{p.with_suffix(".mask.png")}" mask')
    lines += [
        "-align",
        "-selectMaximalComponent",
        "-setReconstructionRegionAuto",
        "-calculateNormalModel",
        "-selectMarginalTriangles", "-removeSelectedTriangles",
        "-simplify 400000",
        "-calculateTexture",
        f'-save "{DIR / "huvud.rsproj"}"',
        f'-exportSelectedModel "{DIR / "huvud.obj"}"',
        "-quit",
    ]
    (DIR / "huvud.rscmd").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(imgs)} bilder -> {DIR / 'huvud.rscmd'}")


if __name__ == "__main__":
    main()
