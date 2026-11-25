# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller single-folder (onedir) spec for ScreenPilot."""

import sys
from pathlib import Path

block_cipher = None

hidden_imports = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "pynput.keyboard._win32",
    "pynput.keyboard._darwin",
    "pynput.keyboard._xorg",
    "pynput.mouse._win32",
    "pynput.mouse._darwin",
    "pynput.mouse._xorg",
    "faster_whisper",
    "ctranslate2",
    "sounddevice",
    "webrtcvad",
    "pyttsx3",
    "pyttsx3.drivers",
    "pyttsx3.drivers.sapi5",
    "pyttsx3.drivers.nsss",
    "pyttsx3.drivers.espeak",
]

datas = [
    ("settings.yaml", "."),
    ("safety_rules.yaml", "."),
]

icon_file = None
if sys.platform.startswith("win") and Path("assets/screenpilot.ico").is_file():
    icon_file = "assets/screenpilot.ico"
elif sys.platform == "darwin" and Path("assets/screenpilot.icns").is_file():
    icon_file = "assets/screenpilot.icns"
elif Path("assets/screenpilot.png").is_file():
    icon_file = "assets/screenpilot.png"

a = Analysis(
    ["src/screenpilot/__main__.py"],
    pathex=["src"],
    binaries=[],
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ScreenPilot",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ScreenPilot",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="ScreenPilot.app",
        icon=icon_file,
        bundle_identifier="dev.screenpilot.app",
        info_plist={
            "NSMicrophoneUsageDescription": "ScreenPilot uses the microphone for local voice commands.",
            "NSAppleEventsUsageDescription": "ScreenPilot detects the active window for safety checks.",
        },
    )
