<p align="center">
  <img src="assets/icon.png" width="128" alt="NPU FrameGen icon" />
</p>

<h1 align="center">NPU FrameGen (AMD XDNA 2)</h1>

<p align="center">
  <b>Real-time Game Frame Generation offloaded to the 50 TOPS AMD XDNA 2 NPU</b><br/>
  Native Rust · Direct3D 11 · HLSL · Windows ML (VitisAI EP) · RIFE v4.26 INT8
</p>

---

## Why?

On 13–17W handhelds like the **ROG Xbox Ally X (Ryzen AI Z2 Extreme)** or Ryzen AI 300 laptops, traditional GPU frame generators (FSR FG, Lossless Scaling) compete with the game for the same power-limited iGPU — costing **20–30% of your base FPS**.

**NPU FrameGen** moves the optical-flow neural network (**RIFE v4.26 B0**, INT8 QDQ pre-compiled to XDNA 2 EP Context) onto the **dedicated AMD XDNA 2 NPU**, leaving the Radeon 890M iGPU free for the game.

### Verified Benchmarks — *Death Stranding* (13W TDP, FSR 4.1.2 INT8 Lite Quality)

| Mode (ROG Xbox Ally X, 13W) | Output FPS | 1% Low | p99 Frametime | Base FPS Drop |
|---|---:|---:|---:|---:|
| No FrameGen (1080p) | `41–44 FPS` | `31.6 FPS` | `31.67 ms` | — |
| OptiScaler + FSR FG (GPU, 1080p) | `62.2 FPS` | `44.9 FPS` | `22.25 ms` | `−24% .. −30%` |
| **NPU FrameGen (XDNA 2, 1080p 2×)** | **`71.2–74.4 FPS`** | **`60.0 FPS`** | **`16.68 ms`** | **`−13% .. −20%`** |
| **NPU FrameGen (XDNA 2, 900p 2×)** | **`82–84.7 FPS`** | **`71.0 FPS`** | **`14.40 ms`** | **`~2–4%` (−1–2 FPS)** |

---

## Features

- **Zero-injection universal overlay:** Works on any Borderless / Windowed game via DXGI Desktop Duplication + Flip-Model VRR (`DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING`, 100% `Hardware: Independent Flip`). Anti-cheat friendly.
- **Pre-compiled XDNA 2 EP Context (~1.7s startup):** Runs `RIFE v4.26 encode + block0` at `384×224` (~3.8 ms on XDNA 2 NPU) and outputs native `192×112` `R16G16B16A16_SNORM` flow + `R8_UNORM` occlusion mask.
- **Zero-stall pipelined architecture:** Dedicated high-priority NPU worker thread, 4-texture GPU ring, triple-buffered `DO_NOT_WAIT` staging readback, `frame_id` staleness guard, scene-cut detection, and auto-idle NPU sleep on static screens.
- **Modes:** Fixed **`2X` / `3X`** + true fractional-clock Adaptive (**`A72` / `A90` / `A120`**).
- **In-Game Overlay & Controls:**
  - Lossless-Scaling-style FPS pill (`real / out`) + SteamOS Gamescope-style live frametime graph.
  - **7-row Gamepad Menu (`View + Menu`):** `MODE`, `SHARP` (AMD CAS), `SPLIT` (50/50 comparison), `GRAPH`, `FPS`, `BOOT` (Windows logon autostart), `FG`, with XInput rumble feedback and persistent `npu_fg.cfg`.
  - **System Tray Icon:** Left-click to toggle FG, right-click for Toggle / Menu / Start at Windows Boot / Quit.
  - **Auto-discovery of WinML AMD NPU EP:** Automatically locates the latest installed `Microsoft.WinML.AMD.NPU.EP.Framework*` package in `WindowsApps`.
  - **100% touchscreen & mouse click-through** + automatic resolution-switch recovery (`DXGI_ERROR_ACCESS_LOST`).

---

## Controls

| Action | Gamepad | Keyboard |
|---|---|---|
| Toggle FrameGen ON / OFF | `View + R3` | `Ctrl + Alt + S` |
| Open / Close In-Game Menu | `View + Menu` | `Ctrl + Alt + M` |
| Quick 2× / 3× Mode | `View + D-Pad Down / Up` | `Ctrl + Alt + 2` / `3` |
| 50/50 Split-Screen Comparison | Menu → `SPLIT` | `Ctrl + Alt + C` |
| Quit | Tray → `Quit NPU-FG` | `Ctrl + Alt + Q` |

---

## Requirements & Build

- **Hardware:** AMD Ryzen AI PC / Handheld with **XDNA 2 NPU** (e.g., ROG Xbox Ally X / Ryzen AI Z2 Extreme, Ryzen AI 300 Strix Point / Strix Halo).
- **OS:** Windows 11 with **Windows ML AMD NPU Execution Provider** (`Microsoft.WinML.AMD.NPU.EP.Framework`).
- **Runtime files placed alongside `npu_fg.exe`:**
  - `onnxruntime.dll` (ONNX Runtime 1.25+ WinML build)
  - `rife426_encode_384x224_ctx.onnx` & `rife426_block0_384x224_ctx.onnx` (INT8 QDQ XDNA 2 EP Context models)

### Build from source

```bash
cargo build --release
```

Run hidden in background (for autostart / tray):

```bash
npu_fg.exe --start-hidden
```

---

## License

MIT — see [LICENSE](LICENSE).
