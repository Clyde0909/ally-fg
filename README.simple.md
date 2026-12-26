<p align="center">
  <img src="assets/icon.png" width="96" alt="">
</p>

<h1 align="center">NPU FrameGen</h1>

<p align="center">
  Smoother gameplay on Windows 11 handhelds and PCs with an AMD XDNA 2 NPU.
</p>

NPU FrameGen adds frames between the ones your game renders. It uses the AI processor built into your AMD chip to estimate motion, then uses the GPU to draw the extra frames.

For example, if your game runs at 40 FPS, **2X** targets 80 FPS on screen. Camera movement can look smoother, but the game still responds to input at its original pace. For the best feel, aim for at least 30 FPS in the game with frame generation on.

## What you need

- **Windows 11** and an **AMD XDNA 2 NPU**. Tested on the ROG Xbox Ally X with the Ryzen AI Z2 Extreme.
- The AMD NPU driver and the Windows ML AMD NPU Execution Provider.
- A game running in **Borderless Windowed** or **Windowed** mode.

## Get started

1. Open **Releases** on this GitHub project and download both files from the same release.
   - `npu_fg.exe` — the app
   - `NPU-FrameGen-Runtime-XDNA2-win-x64.zip` — the files it needs to run
2. Extract the ZIP to a folder you can write to. Put `npu_fg.exe` next to `onnxruntime.dll` and the `.onnx` files.
3. Start your game in **Borderless Windowed** mode, then double-click `npu_fg.exe` and switch back to the game.

**Frame generation is already on.** The first launch uses **2X**. Look for the FPS counter in the top-left corner. The first number shows the captured frame rate and the second shows the output rate.

Try a slow camera turn. Press **Alt + Page Up** once to turn frame generation off, then again to turn it back on and compare.

## Controls

| Action | Controller | Keyboard |
|---|---|---|
| Turn frame generation on or off | View + press the right stick | Alt + Page Up |
| Open or close the menu | View + Menu | Alt + Page Down |
| Switch to 2X or 3X | View + D-pad Down or Up | Ctrl + Alt + 2 or 3 |
| Compare both views side by side | Choose **SPLIT** in the menu | Ctrl + Alt + C |
| Quit the app | — | Ctrl + Alt + Q |

Use the controller’s **D-pad** to navigate the menu. Press **Up / Down** to select a setting, **Left / Right** to change it, and **B** to close. You can also right-click the app icon in the Windows system tray to turn frame generation on or off, open the menu, or quit.

**ROG Ally tip** — In Armoury Crate SE, map the rear buttons **M1** and **M2** to **Alt + Page Up** and **Alt + Page Down**. That gives you one button for frame generation and one for the menu.

## Which mode should I use?

Start with **2X** and leave **FLOW** on **B0**. If the game already feels responsive, try a higher output rate.

| Mode | What it does |
|---|---|
| **2X · 3X · 4X** | Targets a multiple of the captured frame rate, up to 120 FPS. |
| **A60 · A72 · A90 · A120** | Targets a specific output rate. For example, A90 aims for 90 FPS as the game’s frame rate changes. |

The app remembers your mode, flow setting, FPS counter and graph preferences for each game.

## Common questions

**The FPS counter is high, but the controls feel slow. What helps?**

Check the first number on the counter. If it’s below 30, try lowering the game’s graphics settings or render resolution. Fast turns can also show visual artifacts when the game’s frame rate is low.

**I opened the app, but there’s no window.**

The app runs in the system tray. Look under the hidden icons near the Windows clock. If you see the icon but no overlay, check that the game is in windowed or borderless mode and that **FG** and **FPS** are on in the menu.

**The app reports an NPU startup error.**

Check that the runtime ZIP is extracted and the files below are in the same folder. If they’re present, check your AMD NPU driver and the Windows ML provider (`Microsoft.WinML.AMD.NPU.EP.Framework`).

```text
npu_fg.exe
onnxruntime.dll
rife_encode_384x224_ctx.onnx
rife_block0_384x224_ctx.onnx
rife_block1_384x224_ctx.onnx   (optional, for B1)
```

**Can I use it in multiplayer games?**

NPU FrameGen captures the screen and draws an overlay without injecting code into the game. Check your game’s rules for third-party overlays before using it online.

<details>
<summary><strong>Startup, updates and removal</strong></summary>

- To start with Windows, enable **BOOT** in the menu. The app starts in the tray with frame generation off.
- To update, quit the app and replace the app and runtime files together. Keep `npu_fg.cfg` and `npu_fg_profiles.ini` to preserve your settings.
- To uninstall, turn off **BOOT**, quit the app and delete its folder.

</details>

<details>
<summary><strong>Build from source</strong></summary>

On Windows, run the following command from the project folder with Rust and the MSVC build tools installed.

```powershell
cargo build --release --locked
```

Copy `target\release\npu_fg.exe` into the extracted runtime folder. The runtime files are distributed separately from the source code.

To start in the tray with frame generation off, run this from the runtime folder.

```powershell
.\npu_fg.exe --start-hidden
```

</details>

## License

[MIT](LICENSE)
