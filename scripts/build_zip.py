"""Build the installable Blender extension zip: python scripts/build_zip.py -> dist/nedo_cloth-<version>.zip"""
import pathlib
import re
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "nedo_cloth"
version = re.search(r'^version = "([^"]+)"', (SRC / "blender_manifest.toml").read_text(), re.M).group(1)
out = ROOT / "dist" / f"nedo_cloth-{version}.zip"
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(SRC.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            z.write(path, path.relative_to(SRC).as_posix())
print(out, out.stat().st_size, "bytes")
