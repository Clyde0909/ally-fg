<p align="center">
  <img src="assets/icon.png" width="128" alt="NPU FrameGen icon" />
</p>

<h1 align="center">NPU FrameGen (AMD XDNA 2)</h1>

<p align="center">
  <b>Real-time Game Frame Generation offloaded to the AMD XDNA 2 NPU</b><br/>
  Native Rust · Direct3D 11 · HLSL FP16 · Windows ML (VitisAI EP) · RIFE v4.25 Lite
</p>

---

## Why?

On power-limited handhelds like the **ROG Xbox Ally X (Ryzen AI Z2 Extreme)**, traditional GPU frame generators compete with the game for the same iGPU. **NPU FrameGen (`v0.4.3-rc.1`)** offloads the optical-flow neural network (**RIFE v4.25 Lite `block0`**, compiled natively to **XDNA 2 `bfloat16`**) onto the dedicated **AMD XDNA 2 NPU**, reducing iGPU overhead to lightweight frame capture, downscale, refinement, and warping.

> **Tested Hardware:** Verified on **ROG Xbox Ally X** (Ryzen AI Z2 Extreme, Windows 11, 1600×900 Borderless). Other AMD XDNA 2 devices (Ryzen AI 300 Strix Point / Strix Halo) are supported experimentally.

---

## Features

- **Native XDNA 2 `bfloat16` Optical Flow (`block0`, ~4.75 ms):** Runs `RIFE v4.25 Lite` (`rife_encode_384x224_ctx.onnx` + native `bfloat16` `rife_block0_384x224_ctx.onnx`, optional `rife_block1_384x224_ctx.onnx`).
- **Low-Latency `EXP_AB` Pipeline:** Early `DO_NOT_WAIT` staging readback + Win32 Event `WaitForMultipleObjects` NPU wakeup + 2-slot refined flow (`flow_ref[0..2]`) + unified QPC `LastPresentTime` timeline (`S = t − D`).
- **Universal 1:1 Thin HUD & Crosshair Lock:** High-frequency contrast detection (`t` vs `384×224` `td`) + ghost-copy suppression in `ps_warp` keeps 1–2 px crosshairs and thin HUD elements locked without per-game coordinates.
- **Seamless Toggle Transitions:** Brief internal extrapolation bridge ramps lag smoothly on enable (`0.90 s`) and disable (`0.45 s`), avoiding abrupt visual snaps when toggling FG mid-motion.
- **Zero-Injection Overlay:** Works on **Borderless / Windowed** games via DXGI Desktop Duplication + Flip-Model VRR (`DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING`, `Hardware: Independent Flip`). Standard Win32 `RegisterHotKey` (no `WH_KEYBOARD_LL` global keyboard hook).
- **Unified Decoupled Fractional Clock:** Smooth pacing across 7 modes — **`2X` / `3X` / `4X` / `A60` / `A72` / `A90` / `A120`** — using Windows 11 High-Resolution Waitable Timers.
- **True 0% Idle + 30 Hz Static Screen Throttle:** Releases DXGI Desktop Duplication when FG is OFF, and drops repeated `Present` calls to 30 Hz after 0.6 s of static screen (pause/menus/desktop).
- **Per-Game Auto-Profiles (`npu_fg_profiles.ini`):** Automatically loads/saves `MODE / FLOW / GRAPH / FPS` per foreground game `.exe`.
- **In-Game Overlay & Polish:**
  - FPS pill (`real / out`) + Gamescope-style live frametime graph (adaptive colors relative to target output FPS).
  - **7-row Gamepad Menu (`View + Menu` / `Alt + PageDown`):** `MODE`, `FLOW` (`B0/B1`), `SPLIT`, `GRAPH`, `FPS`, `BOOT`, `FG`, with XInput rumble feedback.
  - **No console window**, single-instance guard, tensor shape validation, friendly startup/inference error dialogs, system tray icon, auto-discovery of `Microsoft.WinML.AMD.NPU.EP.Framework*`, and automatic resolution-switch recovery.

---

## Controls

| Action | Gamepad | Keyboard (No `Ctrl`!) | Legacy Keyboard |
|---|---|---|---|
| Toggle FrameGen ON / OFF | `View + R3` | **`Alt + PageUp`** | `Ctrl + Alt + S` |
| Open / Close In-Game Menu | `View + Menu` | **`Alt + PageDown`** | `Ctrl + Alt + M` |
| Quick 2× / 3× Mode | `View + D-Pad Down / Up` | — | `Ctrl + Alt + 2` / `3` |
| 50/50 Split-Screen Comparison | Menu → `SPLIT` | — | `Ctrl + Alt + C` |
| Quit | Tray → `Quit NPU-FG` | — | `Ctrl + Alt + Q` |

> **ROG Ally / Handheld Tip:** Bind your rear **M1 / M2** paddles in Armoury Crate SE to **`Alt + PageUp`** and **`Alt + PageDown`**. Because neither uses `Ctrl`, your character will not accidentally crouch when toggling FrameGen.

---

## Requirements & Quick Start

- **Hardware:** AMD Ryzen AI PC / Handheld with **XDNA 2 NPU** (tested on ROG Xbox Ally X).
- **OS:** Windows 11 with **AMD NPU driver** and **Windows ML AMD NPU Execution Provider** (`Microsoft.WinML.AMD.NPU.EP.Framework`).
- **Runtime files placed in a writable folder alongside `npu_fg.exe`:**
  - `onnxruntime.dll` (ONNX Runtime 1.25.2+ WinML build)
  - `rife_encode_384x224_ctx.onnx`
  - `rife_block0_384x224_ctx.onnx` (native XDNA 2 `bfloat16`)
  - `rife_block1_384x224_ctx.onnx` (optional `B1` refinement model)

### Quick Start

1. Extract the release package into a writable folder (keep `npu_fg.exe`, `onnxruntime.dll`, and `rife_*_ctx.onnx` together).
2. Launch your game in **Borderless Windowed** or **Windowed** mode.
3. Run **`npu_fg.exe`** — on normal launch FrameGen starts **active** (`Alt + PageUp` / `View + R3` toggles it OFF/ON; `Alt + PageDown` / `View + Menu` opens the menu).
   - To start quietly in the tray with FrameGen **OFF**, launch `npu_fg.exe --start-hidden` (this is also what `BOOT: ON` uses).
4. Before moving or deleting the folder, turn **`BOOT: OFF`** in the menu and exit via Tray → **Quit NPU-FG** (or `Ctrl + Alt + Q`).

### Build from source

```bash
cargo test --release --locked
cargo build --release --locked
```

---

## Troubleshooting & Notes

- **Game must be in Borderless Windowed or Windowed mode.** Exclusive Fullscreen bypasses DXGI Desktop Duplication.
- **Recommended base framerate:** For comfortable input feel, aim for **30+ base FPS** (with FG enabled). Below ~22 FPS, heavy GPU-bound games may feel sluggish regardless of output FPS.
- **Signing & Verification:** Pre-built `.exe` files are currently unsigned. Always download from the official GitHub Releases page, verify `SHA-256` checksums before running (do not run if the hash mismatches), or build locally from source with `cargo build --release --locked`.
- **Anti-Cheat Disclaimer:** NPU FrameGen performs **no DLL injection** and **no game memory reads**, using only standard Windows APIs (`IDXGIOutputDuplication` + `RegisterHotKey`, no `WH_KEYBOARD_LL` hook). However, compatibility with kernel anti-cheats is **not guaranteed** — use in competitive multiplayer games at your own risk.

---

## License & Third-Party Notices

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
