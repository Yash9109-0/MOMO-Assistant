# ScreenPilot Platform Notes & Known Limitations

## Windows 10 / 11

- **DPI Scaling (100% / 125% / 150% / 200% & Mixed-DPI Multi-Monitor)**:
  `mss` and `PySide6` enable Per-Monitor DPI awareness on the process. Both `mss` screen capture and `pyautogui` mouse events operate in physical pixels (`scale_factor = 1.0`), including monitors with negative offsets.
- **Elevated (Administrator) Windows & UAC Prompts**:
  Windows UIPI blocks non-elevated processes from sending mouse/keyboard input to elevated (Admin) windows, and UAC secure-desktop prompts block `mss` (`BitBlt: Access is denied`). Launch ScreenPilot as Administrator if you need to control elevated apps.
- **Screen Locked / Screensaver**:
  `mss` raises `ScreenShotError` when the desktop is locked or a screensaver is active. ScreenPilot catches this cleanly and reports `ScreenCaptureUnavailableError`.

## macOS 12+ (Intel & Apple Silicon)

- **Required Permissions**:
  Grant all three permissions to your terminal or Python interpreter under **System Settings → Privacy & Security**:
  1. **Screen Recording** (for `mss` screenshots)
  2. **Accessibility** (for `pyautogui` mouse/keyboard control)
  3. **Input Monitoring** (for `pynput` global hotkeys — without this, `pynput` listeners cannot capture global key events)
  4. **Microphone** (for `sounddevice` voice input)
- **Retina vs. External Monitors**:
  `mss` captures physical backing pixels (2x on Retina) while `CGDisplayBounds` and `pyautogui` use logical points. `MssScreenCapturer` computes `scale_factor = raw_width / logical_width` **per monitor**, so a 2x Retina primary display and a 1x external monitor work together accurately.
- **Modifier Keys**:
  Use `cmd` (`command`) for macOS shortcuts (`cmd+c`, `cmd+v`, `cmd+q`, `cmd+tab`). `ctrl` stays `ctrl` unless `cmd` is specified.
- **PyInstaller Code-Signing & Notarization**:
  PyInstaller `.app` bundles that are unsigned or ad-hoc signed will trigger macOS Gatekeeper ("cannot be opened because the developer cannot be verified"). For local use, right-click → **Open** or run `xattr -dr com.apple.quarantine dist/ScreenPilot.app`. For distribution, sign with an Apple Developer ID certificate (`codesign --deep --force --options runtime --sign "Developer ID Application: ..." dist/ScreenPilot.app`) and notarize with `xcrun notarytool submit`. Note that TCC permissions (Screen Recording, Accessibility, Input Monitoring, Microphone) are bound to the app's bundle identifier and code signature.

## Linux (Ubuntu / Fedora on X11)

- **X11 vs. Wayland**:
  Wayland blocks cross-app screen capture (`mss`), synthetic input (`pyautogui`), and global hotkeys (`pynput`). Switch to an **X11** session at login (e.g., *Ubuntu on Xorg*) or run under XWayland where supported.
- **Required System Packages**:
  Install `portaudio`, `xdotool`, `scrot` or `gnome-screenshot`, `xclip`, `python3-tk`, `python3-xlib`, and `libxcb-cursor0` (required by Qt6/PySide6 on X11) via `scripts/install_linux.sh`.

## General Edge Cases

- **Full-Screen Games / Exclusive DirectX/Metal**:
  Exclusive full-screen apps may intercept raw input or return black frames; switch the app to Borderless Windowed mode.
- **Remote Desktop (RDP / VNC / Parsec) & Virtual Machines**:
  Disconnecting an RDP session locks the remote desktop and pauses GUI rendering (`mss` will fail until reconnected). Inside VMs, ensure Guest Additions / spice-vdagent is running and disable mouse pointer integration quirks if cursor offsets drift.
- **Offline First-Run for Voice (`faster-whisper`)**:
  Models are cached under `voice.model_dir` (`models/whisper` by default). On first run without internet, `SpeechToText` raises a clear message instructing you to connect once to download the model.
