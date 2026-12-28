# Third-Party Notices

Ally FrameGen's Rust application source code (`ally_fg.exe`, HLSL shaders, and NPU host runner) is original clean-room code licensed under the [MIT License](LICENSE).

Ally FrameGen incorporates or distributes the following third-party components and pretrained model weights:

## Runtime Components (distributed in release runtime packages)

1. **ONNX Runtime (`onnxruntime.dll`)**
   - Copyright (c) Microsoft Corporation. All rights reserved.
   - License: MIT License (`https://github.com/microsoft/onnxruntime/blob/main/LICENSE`)
   - Third-party notices: `https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt`

2. **AllyFG-DualPyr v4-Fast Pretrained Weights (`v4_enc_ctx.onnx`, `v4_coarse_ctx.onnx`, `v4_ref4_ctx.onnx`)**
   - Architecture and training code: clean-room implementation (MIT License).
   - Pretrained weights distributed with v0.5.0 were trained using gameplay sequences from **D2E-Original** (`https://huggingface.co/datasets/open-world-agents/D2E-Original`, licensed under **CC BY-NC 4.0**).
   - Accordingly, the v0.5.0 pretrained `.onnx` model weights are distributed under **CC BY-NC 4.0** (free for personal, non-commercial use and redistribution with attribution; commercial use of these specific `.onnx` weight files is not permitted). Future releases retrained exclusively on permissively licensed data will ship under MIT.

## Rust Crates (compiled into `ally_fg.exe`, see `Cargo.lock`)

- **`windows` (`windows-rs`)** — Copyright (c) Microsoft Corporation — Dual-licensed under MIT OR Apache-2.0 (`https://github.com/microsoft/windows-rs`)
- **`libloading`** — Copyright (c) Simonas Kazlauskas — ISC License (`https://github.com/nagisa/rust_libloading`)
- **`winresource`** (build-time only) — MIT License (`https://github.com/mxre/winres`)
