import platform
import shutil
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # setuptools < 70.1
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

_DIR = Path(__file__).parent
_SRC_LIB_DIR = _DIR / "lib"
_DEST_LIB_DIR = _DIR / "pymicro_wakeword" / "lib"

# The bundled libtensorflowlite_c.dylib declares a minimum of macOS 15.2, so
# wheel would tag it macosx_15_0, but it loads and runs on macOS 14 (see
# issue #23). Tag the wheel for 14.0 so pip doesn't fall back to the sdist.
_MACOS_PLAT = "macosx_14_0_arm64"


def _get_platform() -> str:
    machine = platform.machine().lower()
    is_arm64 = ("aarch" in machine) or (machine == "arm64")
    is_arm32 = machine.startswith("armv") or machine in ("arm", "armhf", "armel")
    is_amd64 = machine in ("x86_64", "amd64")
    system = sys.platform

    if system.startswith("linux"):
        if is_arm64:
            return "linux_arm64"
        if is_arm32:
            return "linux_armv7l"
        if is_amd64:
            return "linux_amd64"

    if system == "win32" and is_amd64:
        return "windows_amd64"

    if system == "darwin" and is_arm64:
        return "darwin_arm64"

    raise RuntimeError(
        f"No prebuilt tensorflowlite_c library for {system}/{machine}"
    )


class BinaryDistribution(Distribution):
    def has_ext_modules(self):  # platform wheel
        return True


def _copy_platform_lib() -> None:
    """Copy the tensorflowlite_c library for the build host into the package.

    The sdist carries the libraries for every supported platform under lib/
    (and never pymicro_wakeword/lib/), so a wheel built from it must pick the
    one matching the host. This runs at import time so the file exists before
    setuptools collects package data.
    """
    if not _SRC_LIB_DIR.is_dir():
        return

    try:
        src_dir = _SRC_LIB_DIR / _get_platform()
    except RuntimeError:
        # Let sdist builds work anywhere; build_py fails below instead.
        return

    if _DEST_LIB_DIR.exists():
        shutil.rmtree(_DEST_LIB_DIR)
    shutil.copytree(src_dir, _DEST_LIB_DIR)


class build_py(_build_py):
    def run(self):
        if not any(_DEST_LIB_DIR.glob("*tensorflowlite_c.*")):
            _get_platform()  # raises with the platform name if unsupported
            raise RuntimeError(f"No tensorflowlite_c library in {_DEST_LIB_DIR}")

        super().run()


class fixed_tag_bdist_wheel(_bdist_wheel):
    def get_tag(self):
        py, abi, plat = super().get_tag()
        print(f"[bdist_wheel.get_tag] computed: python={py} abi={abi} plat={plat}")
        if plat.startswith("macosx_") and plat.endswith("_arm64"):
            plat = _MACOS_PLAT
            print(f"[bdist_wheel.get_tag] overriding macOS tag: plat={plat}")
        # Force version-agnostic tag for Python 3
        return ("py3", "none", plat)


_copy_platform_lib()

setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": build_py, "bdist_wheel": fixed_tag_bdist_wheel},
)
