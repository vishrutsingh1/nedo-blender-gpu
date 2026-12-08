"""Optional dependency (NVIDIA Warp) installed into this extension's private user folder."""
import importlib
import os
import subprocess
import sys

import bpy

# The default PyPI wheel needs a CUDA 13 driver; NVIDIA's cu12 build works with CUDA 12.x and 13.x drivers.
WARP_SPECS = {
    "win32": "https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0+cu12-py3-none-win_amd64.whl",
    "linux": "https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl",
}
FALLBACK_SPEC = "warp-lang==1.18.0"
SITE_NAME = "warp_cu12"


def site_dir(create=False):
    try:
        return bpy.utils.extension_path_user(__package__, path=SITE_NAME, create=create)
    except Exception:
        path = bpy.utils.user_resource("SCRIPTS", path="nedo_cloth_" + SITE_NAME)
        if create:
            os.makedirs(path, exist_ok=True)
        return path


def add_site_path():
    path = site_dir(create=False)
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)


def warp_installed():
    add_site_path()
    return importlib.util.find_spec("warp") is not None


def install_warp():
    """pip-install NVIDIA Warp into the extension's own folder (no admin rights, no system changes)."""
    target = site_dir(create=True)
    spec = WARP_SPECS.get(sys.platform, FALLBACK_SPEC)

    def run(s):
        return subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps",
                               "--upgrade", "--target", target, s], capture_output=True, text=True)

    result = run(spec)
    if result.returncode != 0:
        subprocess.run([sys.executable, "-m", "ensurepip", "--user"], capture_output=True, text=True)
        result = run(spec)
    add_site_path()
    importlib.invalidate_caches()
    return result.returncode == 0, (result.stdout + result.stderr)[-2000:]
