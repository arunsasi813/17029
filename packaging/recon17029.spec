# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build of the recon17029 command line.

The shipped configuration is bundled read-only so the executable can report
what it is configured for with no files beside it; a deployment still points
--config at its own site file, because subnominals, account codes and
thresholds are site specific and must not be frozen into a binary.
"""

from PyInstaller.utils.hooks import collect_submodules

hidden = (
    # pandas and pyarrow reach parts of themselves dynamically, which a static
    # scan does not see.
    collect_submodules("pandas._libs")
    + collect_submodules("pyarrow")
    + [
        "pyarrow.parquet",
        "pyarrow.dataset",
        "pyarrow._parquet",
        "pyarrow.lib",
        "openpyxl",
        "openpyxl.workbook",
        "yaml",
        "zoneinfo",
    ]
)

analysis = Analysis(
    ["recon17029.py"],
    pathex=["../src"],
    binaries=[],
    datas=[("../config/nominal_17029.yaml", "config")],
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    # Nothing here plots, serves or compiles, so the heavy optional
    # dependencies those pull in are left out of the build.
    excludes=["matplotlib", "IPython", "jupyter", "notebook", "tkinter",
              "PyQt5", "PySide2", "pytest", "sphinx", "numba", "scipy"],
    noarchive=False,
)
pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="recon17029",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
