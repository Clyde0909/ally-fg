<p align="center">
  <img src="assets/icon.png" width="128" alt="NPU FrameGen icon" />
</p>

<h1 align="center">NPU FrameGen (AMD XDNA 2)</h1>

<p align="center">
  <b>Real-time Game Frame Generation offloaded to the 50 TOPS AMD XDNA 2 NPU</b><br/>
  Native Rust · Direct3D 11 · HLSL FP16 · Windows ML (VitisAI EP) · RIFE v4.25 Native BFloat16
</p>

---

## Why?

On 13–17W handhelds like the **ROG Xbox Ally X (Ryzen AI Z2 Extreme)** or Ryzen AI 300 laptops, traditional GPU frame generators (FSR FG, Lossless Scaling) compete with the game for the same power-limited iGPU — costing **20–30% of your base FPS** and adding severe GPU queue latency.

**NPU FrameGen (`v0.4.2`)** moves the optical-flow neural network (**RIFE v4.25 Lite `block0`**, compiled 100% natively to **XDNA 2 `bfloat16`**, 12.1× lower MAE than INT8) onto the **dedicated AMD XDNA 2 NPU**, leaving the Radeon 890M iGPU free for the game.

### Verified Benchmarks — ROG Xbox Ally X (1600×900)

| Title & Mode | Output FPS | Base Game FPS | p95 / Max Frametime | Overlay GPU Busy |
|---|---:|---:|---:|---:|
| *The Outer Worlds 2* — Lossless Scaling (`A120`) | `34.8 FPS` | `16.1 FPS` | `max 121.9 ms` | `11.59 ms` |
| *The Outer Worlds 2* — **NPU FrameGen `v0.4.2` (`A120`)** | **`90–95 FPS`** | **`22.4–23.1 FPS`** | **`p95 12.9 ms / max 14.4 ms`** (`std 1.1 ms`) | **`4.87–5.35 ms`** |
| *Death Stranding* — No FrameGen | `47.0 FPS` | `47.0 FPS` | `p95 24.96 ms` | — |
| *Death Stranding* — **NPU FrameGen `v0.4.2` (`2X`)** | **`82.8 FPS`** | **`41.4 FPS`** | **`p95 13.24 ms / max 15.15 ms`** | **`4.87 ms`** |

*(In short tests on Ally X, the universal HUD/crosshair protection showed no measurable smoothness degradation vs. `v0.4.0`.)*

---

## Features

- **Native XDNA 2 `bfloat16` Optical Flow (~4.75 ms):** Runs `RIFE v4.25` (`rife_encode_384x224_ctx.onnx` + native `bfloat16` `rife_block0_384x224_ctx.onnx`, optional `rife_block1_384x224_ctx.onnx`) with zero INT8 quantization clipping or calibration needed.
- **Ultra-Low-Latency `EXP_AB` Pipeline:** Early `DO_NOT_WAIT` staging readback (~4.0 ms) + Win32 Event `WaitForMultipleObjects` NPU wakeup (~0.35 ms) + 2-slot refined flow (`flow_ref[0..2]`) + unified QPC `LastPresentTime` timeline (`S = t − D`) with strict monotonic pair/generation contracts.
- **Universal 1:1 Thin HUD & Crosshair Lock:** High-frequency contrast detection (`t` vs L2-cached `384×224` `td`) + ghost-copy suppression in `ps_warp` keeps 1–2 px crosshairs and thin HUD elements pixel-locked with zero per-game coordinates.
- **Seamless Toggle Transitions:** Brief internal extrapolation bridge ramps lag smoothly on enable (`0.90 s`) and disable (`0.45 s`), eliminating backward/forward jumps when toggling FG mid-motion.
- **Zero-Injection Universal Overlay:** Works on any **Borderless / Windowed** game via DXGI Desktop Duplication + Flip-Model VRR (`DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING`, `Hardware: Independent Flip`). Standard Win32 `RegisterHotKey` (no `WH_KEYBOARD_LL` global keyboard hook).
- **Unified Decoupled Fractional Clock:** Smooth jitter-absorbing pacing for all 7 modes — **`2X` / `3X` / `4X` / `A60` / `A72` / `A90` / `A120`** — powered by Windows 11 High-Resolution Waitable Timers (0% CPU spin).
- **True 0% Idle + 30 Hz Static Screen Throttle:** Releases DXGI Desktop Duplication when FG is OFF, and drops repeated `Present` calls to 30 Hz after 0.6 s of confirmed static screen (pause/menus/desktop) while keeping capture & XInput wakeup `<= 4 ms`.
- **Per-Game Auto-Profiles (`npu_fg_profiles.ini`):** Automatically detects the active game `.exe` and loads/saves its preferred `MODE / FLOW / GRAPH / FPS` settings.
- **In-Game Overlay & Polish:**
  - Lossless-Scaling-style FPS pill (`real / out`) + Gamescope-style live frametime graph (adaptive colors relative to target output FPS).
  - **7-row Gamepad Menu (`View + Menu` / `Alt + PageDown`):** `MODE`, `FLOW` (`B0/B1`), `SPLIT`, `GRAPH`, `FPS`, `BOOT`, `FG`, with XInput rumble feedback.
  - **No console window**, single-instance guard, friendly startup error dialogs, system tray icon, auto-discovery of `Microsoft.WinML.AMD.NPU.EP.Framework*`, and automatic resolution-switch recovery.

---

## Controls

| Action | Gamepad | Keyboard (No `Ctrl`!) | Legacy Keyboard |
|---|---|---|---|
| Toggle FrameGen ON / OFF | `View + R3` | **`Alt + PageUp`** | `Ctrl + Alt + S` |
| Open / Close In-Game Menu | `View + Menu` | **`Alt + PageDown`** | `Ctrl + Alt + M` |
| Quick 2× / 3× Mode | `View + D-Pad Down / Up` | — | `Ctrl + Alt + 2` / `3` |
| 50/50 Split-Screen Comparison | Menu → `SPLIT` | — | `Ctrl + Alt + C` |
| Quit | Tray → `Quit NPU-FG` | — | `Ctrl + Alt + Q` |

> **ROG Ally / Handheld Tip:** Bind your rear **M1 / M2** paddles in Armoury Crate SE to **`Alt + PageUp`** and **`Alt + PageDown`**. Because neither uses `Ctrl`, your character will never accidentally crouch when toggling FrameGen!

---

## Requirements & Setup

- **Hardware:** AMD Ryzen AI PC / Handheld with **XDNA 2 NPU** (e.g., ROG Xbox Ally X / Ryzen AI Z2 Extreme, Ryzen AI 300 Strix Point / Strix Halo).
- **OS:** Windows 11 with **AMD NPU driver** and **Windows ML AMD NPU Execution Provider** (`Microsoft.WinML.AMD.NPU.EP.Framework`).
- **Runtime files placed alongside `npu_fg.exe`:**
  - `onnxruntime.dll` (ONNX Runtime 1.25.2+ WinML build)
  - `rife_encode_384x224_ctx.onnx` (XDNA 2 EP Context)
  - `rife_block0_384x224_ctx.onnx` (RIFE v4.25 Lite native XDNA 2 **`bfloat16`** EP Context)
  - `rife_block1_384x224_ctx.onnx` (optional `B1` refinement model)

### Quick Start (Pre-built Release)

1. From the latest **GitHub Release**, download:
   - `npu_fg.exe` *(built transparently from source via GitHub Actions, with `npu_fg.exe.sha256`)*
   - `NPU-FrameGen-Runtime-XDNA2-win-x64.zip` *(contains `onnxruntime.dll` + pre-compiled XDNA 2 RIFE models)*
2. Extract the runtime zip and place `npu_fg.exe` in the same folder.
3. Double-click `npu_fg.exe` (it starts in the system tray). Launch your game in **Borderless Windowed** mode and press **`Alt + PageUp`** (or `View + R3`)!

### Build from source

```bash
cargo build --release --locked
```

Run hidden in background (for autostart / tray):

```bash
npu_fg.exe --start-hidden
```

---

## Troubleshooting & Notes

- **Game must be in Borderless Windowed or Windowed mode.** Exclusive Fullscreen bypasses DXGI Desktop Duplication.
- **Recommended base framerate:** For the best input feel and minimal artifacts, aim for **30+ base FPS** (with FG enabled). Below ~22 FPS, heavy GPU-bound games may feel sluggish regardless of output FPS.
- **Windows SmartScreen:** Pre-built `.exe` releases are currently unsigned, so Windows SmartScreen may show *"Windows protected your PC"* on first run (*More info → Run anyway*). You can always build from source with `cargo build --release --locked`.
- **Anti-Cheat Disclaimer:** NPU FrameGen performs **zero DLL injection**, **zero game memory reads**, and uses only standard Windows APIs (`IDXGIOutputDuplication` + `RegisterHotKey`, no `WH_KEYBOARD_LL` hook). However, use in competitive multiplayer games with kernel anti-cheat at your own discretion.

---

## License

MIT — see [LICENSE](LICENSE).
