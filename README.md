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

**NPU FrameGen (`v0.4.0`)** moves the optical-flow neural network (**RIFE v4.25 Lite `block0`**, compiled 100% natively to **XDNA 2 `bfloat16`**, 12.1× lower MAE than INT8) onto the **dedicated AMD XDNA 2 NPU**, leaving the Radeon 890M iGPU free for the game.

### Verified Benchmarks — ROG Xbox Ally X (1600×900)

| Title & Mode | Output FPS | Base Game FPS | p95 / Max Frametime | Overlay GPU Busy |
|---|---:|---:|---:|---:|
| *The Outer Worlds 2* — Lossless Scaling (`A120`) | `34.8 FPS` | `16.1 FPS` | `max 121.9 ms` | `11.59 ms` |
| *The Outer Worlds 2* — **NPU FrameGen `v0.4.0` (`A120`)** | **`90–95 FPS`** | **`22.4–23.1 FPS`** | **`p95 12.9 ms / max 14.4 ms`** (`std 1.1 ms`) | **`4.87 ms`** |
| *Death Stranding* — No FrameGen | `47.0 FPS` | `47.0 FPS` | `p95 24.96 ms` | — |
| *Death Stranding* — **NPU FrameGen `v0.4.0` (`2X`)** | **`82.8 FPS`** | **`41.4 FPS`** | **`p95 13.24 ms / max 15.15 ms`** | **`4.87 ms`** |

---

## Features

- **Native XDNA 2 `bfloat16` Optical Flow (~4.75 ms):** Runs `RIFE v4.25` (`rife_encode_384x224_ctx.onnx` + native `bfloat16` `rife_block0_384x224_ctx.onnx`, optional `rife_block1_384x224_ctx.onnx`) with zero INT8 quantization clipping or calibration needed.
- **Ultra-Low-Latency `EXP_AB` Pipeline:** Early `DO_NOT_WAIT` staging readback (~4.0 ms) + Win32 Event `WaitForMultipleObjects` NPU wakeup (~0.35 ms) + 2-slot refined flow (`flow_ref[0..2]`) + unified QPC `LastPresentTime` timeline (`S = t − D`) with strict monotonic pair/generation contracts.
- **Zero-injection universal overlay:** Works on any Borderless / Windowed game via DXGI Desktop Duplication + Flip-Model VRR (`DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING`, `Hardware: Independent Flip`). Standard Win32 `RegisterHotKey` (no `WH_KEYBOARD_LL` global keyboard hook).
- **Unified Decoupled Fractional Clock:** Smooth jitter-absorbing pacing for all 5 modes — **`2X` / `3X` / `A72` / `A90` / `A120`** — powered by Windows 11 High-Resolution Waitable Timers (0% CPU spin).
- **True 0% GPU/NPU Idle:** Releases DXGI Desktop Duplication and skips all GPU/NPU work when FG is OFF.
- **Per-Game Auto-Profiles (`npu_fg_profiles.ini`):** Automatically detects the active game `.exe` and loads/saves its preferred `MODE / FLOW / SHARP / GRAPH / FPS` settings.
- **In-Game Overlay & Controls:**
  - Lossless-Scaling-style FPS pill (`real / out`) + SteamOS Gamescope-style live frametime graph.
  - **8-row Gamepad Menu (`View + Menu`):** `MODE`, `FLOW` (`B0/B1`), `SHARP` (AMD CAS with parity on real & generated frames), `SPLIT`, `GRAPH`, `FPS`, `BOOT`, `FG`, with XInput rumble feedback.
  - **System Tray Icon** + auto-discovery of `Microsoft.WinML.AMD.NPU.EP.Framework*` in `WindowsApps` + automatic resolution-switch recovery.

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
  - `onnxruntime.dll` (ONNX Runtime 1.25.2+ WinML build)
  - `rife_encode_384x224_ctx.onnx` (XDNA 2 EP Context)
  - `rife_block0_384x224_ctx.onnx` (RIFE v4.25 Lite native XDNA 2 **`bfloat16`** EP Context)
  - `rife_block1_384x224_ctx.onnx` (optional B1 refinement model)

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
