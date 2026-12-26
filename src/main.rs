mod ort_npu;

use ort_npu::{NpuFlowEngine, ENC_H, ENC_W, FLOW_H, FLOW_W};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use windows::core::{s, w, Interface, PCSTR, PCWSTR, PWSTR};
use windows::Win32::Foundation::{CloseHandle, COLORREF, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{
    CreateWaitableTimerExW, GetCurrentProcess, GetCurrentThread, OpenProcess,
    QueryFullProcessImageNameW, SetPriorityClass, SetThreadPriority, SetWaitableTimer,
    WaitForSingleObject, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, HIGH_PRIORITY_CLASS, INFINITE,
    PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, THREAD_PRIORITY_HIGHEST,
};
use windows::Win32::UI::HiDpi::{SetProcessDpiAwareness, PROCESS_PER_MONITOR_DPI_AWARE};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_CONTROL, VK_LCONTROL, VK_LMENU, VK_MENU, VK_RCONTROL, VK_RMENU,
};
use windows::Win32::UI::Input::XboxController::{
    XInputGetState, XInputSetState, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
    XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
    XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START, XINPUT_STATE,
    XINPUT_VIBRATION,
};
use windows::Win32::UI::Shell::{
    Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW,
};
use windows::Win32::UI::WindowsAndMessaging::*;

const WM_TRAYICON: u32 = WM_APP + 1;
const IDM_TRAY_TOGGLE: usize = 101;
const IDM_TRAY_MENU: usize = 102;
const IDM_TRAY_QUIT: usize = 103;
const IDM_TRAY_BOOT: usize = 104;

static LL_CTRL_DOWN: AtomicBool = AtomicBool::new(false);
static LL_ALT_DOWN: AtomicBool = AtomicBool::new(false);
static AUTOSTART_STATE: AtomicBool = AtomicBool::new(false);
static USE_BLOCK1: AtomicBool = AtomicBool::new(true);
static PENDING_ACTION: AtomicU32 = AtomicU32::new(0); // 1=toggle, 2=2x, 3=3x, 4=quit, 5=split, 6=menu, 7=autostart

unsafe extern "system" fn ll_kbd_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 {
        let kb = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
        let vk = kb.vkCode as u16;
        let is_down = wparam.0 as u32 == WM_KEYDOWN || wparam.0 as u32 == WM_SYSKEYDOWN;
        let is_up = wparam.0 as u32 == WM_KEYUP || wparam.0 as u32 == WM_SYSKEYUP;

        if vk == VK_CONTROL.0 || vk == VK_LCONTROL.0 || vk == VK_RCONTROL.0 {
            if is_down { LL_CTRL_DOWN.store(true, Ordering::Relaxed); }
            else if is_up { LL_CTRL_DOWN.store(false, Ordering::Relaxed); }
        } else if vk == VK_MENU.0 || vk == VK_LMENU.0 || vk == VK_RMENU.0 {
            if is_down { LL_ALT_DOWN.store(true, Ordering::Relaxed); }
            else if is_up { LL_ALT_DOWN.store(false, Ordering::Relaxed); }
        } else if is_down {
            let ctrl = LL_CTRL_DOWN.load(Ordering::Relaxed)
                || (GetAsyncKeyState(VK_CONTROL.0 as i32) as u16 & 0x8000) != 0;
            let alt = LL_ALT_DOWN.load(Ordering::Relaxed)
                || (GetAsyncKeyState(VK_MENU.0 as i32) as u16 & 0x8000) != 0;
            if ctrl && alt {
                match vk as u8 {
                    b'S' => { PENDING_ACTION.store(1, Ordering::Relaxed); }
                    b'2' => { PENDING_ACTION.store(2, Ordering::Relaxed); }
                    b'3' => { PENDING_ACTION.store(3, Ordering::Relaxed); }
                    b'Q' => { PENDING_ACTION.store(4, Ordering::Relaxed); }
                    b'C' => { PENDING_ACTION.store(5, Ordering::Relaxed); }
                    b'M' => { PENDING_ACTION.store(6, Ordering::Relaxed); }
                    _ => {}
                }
            }
        }
    }
    CallNextHookEx(None, code, wparam, lparam)
}

const HLSL_SRC: &str = r#"
Texture2D t0 : register(t0);
Texture2D t1 : register(t1);
Texture2D<float4> tFlow : register(t2);
Texture2D<float> tMask : register(t3);
SamplerState samp : register(s0);

cbuffer Params : register(b0) {
    float2 uRes;
    int uMode;
    int uShowFps;
    int uRealFps;
    int uOutFps;
    float uAlpha;
    int uModeIdx; // 0=2X, 1=3X, 2=A72, 3=A90, 4=A120
    int uSplit;
    int uMenuOpen;
    int uMenuSel;
    int uFlags; // bit0=block1, bit1=fg_on, bit2=cas_sharp, bit3=show_graph, bit4=autostart_on
    float4 uGraph[16]; // 64 recent frametime samples in ms
};

struct VSOut {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

VSOut vs_main(uint id : SV_VertexID) {
    // Single oversized fullscreen triangle (Draw(3,0)): eliminates diagonal 2x2 quad overshading!
    VSOut o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv  = uv;
    return o;
}

float4 ps_downscale(VSOut i) : SV_TARGET {
    // 4-tap box antialiasing filter so thin lines/wires survive downscale to 384x224!
    float2 d = float2(0.25 / 384.0, 0.25 / 224.0);
    float4 c = t0.Sample(samp, i.uv + float2(-d.x, -d.y))
             + t0.Sample(samp, i.uv + float2( d.x, -d.y))
             + t0.Sample(samp, i.uv + float2(-d.x,  d.y))
             + t0.Sample(samp, i.uv + float2( d.x,  d.y));
    return c * 0.25;
}

static const uint GLYPHS[33] = {
    31599u, 29850u, 29671u, 31207u, 18925u, // 0-4
    31183u, 31695u,  9511u, 31727u, 31215u, // 5-9
     4772u,     0u, 23530u, 15083u, 15211u, // / SP A B D
    29391u,  4815u, 31567u, 29847u, 29257u, // E F G I L
    23421u, 23407u, 31599u,  5103u, 31183u, // M N O P S
     9367u, 31597u, 23213u,  1040u,  1488u, // T U X : +
     5393u, 23533u, 23275u                  // > H R
};

bool sample_glyph(int g, int cx, int cy) {
    if (g < 0 || g > 32 || cx < 0 || cx >= 3 || cy < 0 || cy >= 5) return false;
    uint bit = uint(cy * 3 + cx);
    return ((GLYPHS[g] >> bit) & 1u) != 0u;
}

int menu_char(int row, int col) {
    // 8 rows: MODE / FLOW / SHARP / SPLIT / GRAPH / FPS / BOOT / FG
    if (col == 0) return (row == uMenuSel) ? 30 : 11;
    if (col == 1) return 11;
    int b1 = (uFlags & 1);
    int fg = (uFlags & 2);
    int sh = (uFlags & 4);
    int gr = (uFlags & 8);
    int au = (uFlags & 16);
    if (row == 0) { // MODE : 2X / 3X / A72 / A90 / A120
        static const int L[7] = {20, 22, 14, 15, 11, 28, 11};
        if (col < 9) return L[col - 2];
        if (uModeIdx == 0) { if (col == 9) return 2; if (col == 10) return 27; return 11; }
        if (uModeIdx == 1) { if (col == 9) return 3; if (col == 10) return 27; return 11; }
        if (uModeIdx == 2) { if (col == 9) return 12; if (col == 10) return 7; if (col == 11) return 2; return 11; }
        if (uModeIdx == 3) { if (col == 9) return 12; if (col == 10) return 9; if (col == 11) return 0; return 11; }
        if (col == 9) return 12; if (col == 10) return 1; if (col == 11) return 2; if (col == 12) return 0;
        return 11;
    }
    if (row == 1) { // FLOW : B0 / B1
        static const int L[7] = {16, 19, 22, 11, 11, 28, 11};
        if (col < 9) return L[col - 2];
        if (col == 9) return 13;
        if (col == 10) return (b1 != 0) ? 1 : 0;
        return 11;
    }
    if (row == 2) { // SHARP: OFF / ON
        static const int L[7] = {24, 31, 12, 32, 23, 28, 11};
        if (col < 9) return L[col - 2];
        if (col == 9) return 22;
        if (sh != 0) { return (col == 10) ? 21 : 11; }
        return (col == 10 || col == 11) ? 16 : 11;
    }
    if (row == 3) { // SPLIT: OFF / ON
        static const int L[7] = {24, 23, 19, 18, 25, 28, 11};
        if (col < 9) return L[col - 2];
        if (col == 9) return 22;
        if (uSplit != 0) { return (col == 10) ? 21 : 11; }
        return (col == 10 || col == 11) ? 16 : 11;
    }
    if (row == 4) { // GRAPH: ON / OFF
        static const int L[7] = {17, 32, 12, 23, 31, 28, 11};
        if (col < 9) return L[col - 2];
        if (col == 9) return 22;
        if (gr != 0) { return (col == 10) ? 21 : 11; }
        return (col == 10 || col == 11) ? 16 : 11;
    }
    if (row == 5) { // FPS  : ON / OFF
        static const int L[7] = {16, 23, 24, 11, 11, 28, 11};
        if (col < 9) return L[col - 2];
        if (col == 9) return 22;
        if (uShowFps != 0) { return (col == 10) ? 21 : 11; }
        return (col == 10 || col == 11) ? 16 : 11;
    }
    if (row == 6) { // BOOT : ON / OFF
        static const int L[7] = {13, 22, 22, 25, 11, 28, 11};
        if (col < 9) return L[col - 2];
        if (col == 9) return 22;
        if (au != 0) { return (col == 10) ? 21 : 11; }
        return (col == 10 || col == 11) ? 16 : 11;
    }
    if (row == 7) { // FG   : ON / OFF
        static const int L[7] = {16, 17, 11, 11, 11, 28, 11};
        if (col < 9) return L[col - 2];
        if (col == 9) return 22;
        if (fg != 0) { return (col == 10) ? 21 : 11; }
        return (col == 10 || col == 11) ? 16 : 11;
    }
    return 11;
}

float3 draw_menu_hud(float3 base, float2 pos) {
    int mx = int(pos.x) - 14;
    int my = int(pos.y) - 52;
    if (mx < 0 || my < 0 || mx >= 196 || my >= 217) return base;

    bool border = (mx == 0 || my == 0 || mx == 195 || my == 216);
    float3 bg = border ? float3(0.28, 0.72, 0.95) : float3(0.03, 0.04, 0.07);
    float3 col = lerp(base, bg, border ? 0.90 : 0.80);

    int ry = my - 10;
    if (ry < 0 || ry >= 200) return col;
    int row = ry / 25;
    int ly = ry - row * 25;
    if (row == uMenuSel) {
        col = lerp(col, float3(0.10, 0.36, 0.52), 0.55);
    }
    int tx = mx - 10;
    int ty = ly - 5;
    if (tx < 0 || ty < 0 || ty >= 15) return col;
    int slot = tx / 12;
    int lx = tx - slot * 12;
    if (slot < 0 || slot >= 14 || lx >= 9) return col;
    int g = menu_char(row, slot);
    if (sample_glyph(g, lx / 3, ty / 3)) {
        float3 fg = (row == uMenuSel) ? float3(0.40, 1.0, 0.70) : float3(0.90, 0.93, 0.97);
        if (slot >= 9) fg = (row == uMenuSel) ? float3(1.0, 0.95, 0.35) : float3(0.35, 0.85, 1.0);
        return fg;
    }
    return col;
}

// SteamOS Gamescope-style live frametime graph (64 samples, 0..33ms) next to FPS pill!
float3 draw_frametime_graph(float3 base, float2 pos) {
    int gx = int(pos.x) - 146;
    int gy = int(pos.y) - 14;
    if (gx < 0 || gy < 0 || gx >= 134 || gy >= 31) return base;

    bool border = (gx == 0 || gy == 0 || gx == 133 || gy == 30);
    float3 bg = border ? float3(0.20, 0.24, 0.30) : float3(0.03, 0.04, 0.06);
    float3 col = lerp(base, bg, border ? 0.85 : 0.72);

    int ix = gx - 3;
    int iy = 28 - gy; // 0 = bottom (0ms), 26 = top (33ms)
    if (ix < 0 || ix >= 128 || iy < 0 || iy > 26) return col;

    // Subtle horizontal guide lines at 8.3ms (120 FPS) and 16.7ms (60 FPS)
    if (iy == 7 || iy == 13) {
        col = lerp(col, float3(0.25, 0.30, 0.38), 0.55);
    }

    int idx = ix / 2; // 0..63
    float4 v = uGraph[idx >> 2];
    int lane = idx & 3;
    float ft = (lane == 0) ? v.x : ((lane == 1) ? v.y : ((lane == 2) ? v.z : v.w));
    int h = int(clamp(ft / 33.3, 0.0, 1.0) * 25.0);

    float3 bar_col = (ft < 16.8) ? float3(0.22, 0.95, 0.45)
                   : ((ft < 22.5) ? float3(1.0, 0.85, 0.20) : float3(1.0, 0.30, 0.25));
    if (iy == h || iy == h - 1) {
        return bar_col;
    }
    if (iy < h) {
        return lerp(col, bar_col, 0.28);
    }
    return col;
}

float3 draw_fps_hud(float3 base, float2 pos) {
    int bx = int(pos.x) - 14;
    int by = int(pos.y) - 14;
    if (bx < 0 || by < 0 || bx >= 126 || by >= 31) return base;

    // Dark semi-transparent pill with 1px subtle border
    bool border = (bx == 0 || by == 0 || bx == 125 || by == 30);
    float3 bg = border ? float3(0.20, 0.24, 0.30) : float3(0.03, 0.04, 0.06);
    float3 col = lerp(base, bg, border ? 0.85 : 0.72);

    int tx = bx - 9;
    int ty = by - 8;
    if (tx < 0 || ty < 0 || ty >= 15) return col;

    int slot = tx / 12;
    int lx = tx - slot * 12;
    if (slot < 0 || slot >= 9 || lx >= 9) return col;
    int gx = lx / 3;
    int gy = ty / 3;

    int r = clamp(uRealFps, 0, 999);
    int o = clamp(uOutFps, 0, 999);

    int glyph = -1;
    float3 fg = float3(0.95, 0.97, 1.0);
    if (slot == 0) {
        if (r >= 100) glyph = (r / 100) % 10;
    } else if (slot == 1) {
        if (r >= 10) glyph = (r / 10) % 10;
    } else if (slot == 2) {
        glyph = r % 10;
    } else if (slot == 4) {
        glyph = 10; // '/'
        fg = float3(0.35, 0.82, 1.0);
    } else if (slot == 6) {
        glyph = (o >= 100) ? ((o / 100) % 10) : ((o >= 10) ? ((o / 10) % 10) : (o % 10));
        fg = float3(0.25, 1.0, 0.45);
    } else if (slot == 7) {
        if (o >= 100) glyph = (o / 10) % 10;
        else if (o >= 10) glyph = o % 10;
        fg = float3(0.25, 1.0, 0.45);
    } else if (slot == 8) {
        if (o >= 100) glyph = o % 10;
        fg = float3(0.25, 1.0, 0.45);
    }

    if (sample_glyph(glyph, gx, gy)) {
        return fg;
    }
    return col;
}

float color_err(float3 a, float3 b) {
    float3 d = abs(a - b);
    return dot(d, float3(0.30, 0.59, 0.11));
}

// Joint Bilateral Edge-Aware Flow Upsample (full 384x224 flow texels!)
float4 sample_flow_bilateral(float2 uv, float3 center_col) {
    float2 df = float2(1.0 / 384.0, 1.0 / 224.0);
    float4 fl_c = tFlow.Sample(samp, uv);
    float4 acc = fl_c;
    float wsum = 1.0;

    static const float2 N4[4] = {
        float2( 1.0,  0.0), float2(-1.0,  0.0),
        float2( 0.0,  1.0), float2( 0.0, -1.0)
    };
    [unroll]
    for (int k = 0; k < 4; k++) {
        float2 nuv = saturate(uv + N4[k] * df);
        float3 ncol = t1.Sample(samp, nuv).rgb;
        float w = exp(-color_err(center_col, ncol) * 28.0);
        acc += tFlow.Sample(samp, nuv) * w;
        wsum += w;
    }
    return acc / wsum;
}

// Ultra-lightweight pixel shader for Real Frame B (t=1.0): single early-out skips HUD on 97% of pixels!
float4 ps_copy(VSOut i) : SV_TARGET {
    float3 out_col = t1.Sample(samp, i.uv).rgb;
    if (uSplit != 0 && abs(i.pos.x - uRes.x * 0.5) < 1.5) {
        out_col = float3(0.20, 0.90, 1.0);
    }
    if (i.pos.x < 286.0 && i.pos.y < 275.0) {
        if (uShowFps != 0) { out_col = draw_fps_hud(out_col, i.pos.xy); }
        if ((uFlags & 8) != 0) { out_col = draw_frametime_graph(out_col, i.pos.xy); }
        if (uMenuOpen != 0) { out_col = draw_menu_hud(out_col, i.pos.xy); }
    }
    return float4(out_col, 1.0);
}

struct RefineOut {
    float4 flow : SV_TARGET0;
    float  mask : SV_TARGET1;
};

float patch_err(float2 uv, float4 fl, float2 px) {
    float2 o1 = float2(-px.x,  px.y);
    float2 o2 = float2( px.x,  px.y);
    float e0 = color_err(
        t0.SampleLevel(samp, saturate(uv + fl.xy), 0).rgb,
        t1.SampleLevel(samp, saturate(uv + fl.zw), 0).rgb
    );
    float e1 = color_err(
        t0.SampleLevel(samp, saturate(uv + o1 + fl.xy), 0).rgb,
        t1.SampleLevel(samp, saturate(uv + o1 + fl.zw), 0).rgb
    );
    float e2 = color_err(
        t0.SampleLevel(samp, saturate(uv + o2 + fl.xy), 0).rgb,
        t1.SampleLevel(samp, saturate(uv + o2 + fl.zw), 0).rgb
    );
    return e0 * 0.5 + (e1 + e2) * 0.25;
}

// Runs ONCE per real game frame at half screen resolution (e.g. 800x450 / 960x540):
// 3-tap micro-patch Minimum-Error 8-dir Flow Candidate Selection (eliminates jagged contours & per-frame flicker!).
RefineOut ps_refine_flow(VSOut i) {
    float2 px = float2(abs(ddx(i.uv.x)), abs(ddy(i.uv.y)));
    float4 best_fl = tFlow.SampleLevel(samp, i.uv, 0);
    float  best_m  = tMask.SampleLevel(samp, i.uv, 0);
    float best_err = patch_err(i.uv, best_fl, px);

    if (best_err > 0.020) {
        float2 fstep = float2(2.0 / 192.0, 2.0 / 112.0);
        static const float2 OFFS[8] = {
            float2( 0.0,  1.0), float2( 0.0, -1.0),
            float2( 1.0,  0.0), float2(-1.0,  0.0),
            float2( 1.0,  1.0), float2(-1.0,  1.0),
            float2( 1.0, -1.0), float2(-1.0, -1.0)
        };
        float best_score = best_err;
        [unroll]
        for (int k = 0; k < 8; ++k) {
            float2 suv = saturate(i.uv + OFFS[k] * fstep);
            float4 cfl = tFlow.SampleLevel(samp, suv, 0);
            float ce = patch_err(i.uv, cfl, px) + 0.004;
            if (ce < best_score) {
                best_score = ce;
                best_fl = cfl;
                best_m  = tMask.SampleLevel(samp, suv, 0);
            }
        }
        float ze = patch_err(i.uv, float4(0.0, 0.0, 0.0, 0.0), px) + 0.006;
        if (ze < best_score) {
            best_fl = float4(0.0, 0.0, 0.0, 0.0);
            best_m  = 0.5;
        }
    }
    RefineOut o;
    o.flow = best_fl;
    o.mask = best_m;
    return o;
}

float4 ps_warp(VSOut i) : SV_TARGET {
    float3 out_col;
    bool fg_on = (uFlags & 2) != 0;
    bool raw_side = (!fg_on) || (uMode == 1) || (uSplit != 0 && i.uv.x > 0.5);

    if (raw_side) {
        out_col = t1.Sample(samp, i.uv).rgb;
    } else {
        // Ultra-lean 4-fetch warp using pre-refined 384x224 flow & mask + native RDNA 3.5 FP16 (min16float)!
        min16float4 fl = (min16float4)tFlow.Sample(samp, i.uv);
        min16float  m  = (min16float)tMask.Sample(samp, i.uv);
        min16float  a  = (min16float)uAlpha;

        float2 uv0 = i.uv + float2(fl.xy) * (uAlpha * 2.0);
        float2 uv1 = i.uv + float2(fl.zw) * ((1.0 - uAlpha) * 2.0);

        min16float3 best_c0 = (min16float3)t0.Sample(samp, saturate(uv0)).rgb;
        min16float3 best_c1 = (min16float3)t1.Sample(samp, saturate(uv1)).rgb;
        min16float3 d = abs(best_c0 - best_c1);
        min16float best_err = (d.r + d.g + d.b) * min16float(0.3333333);

        // Anti-Ghosting / Disocclusion Confidence (packed FP16 ALU, zero extra texture fetches!)
        min16float fb_err = (min16float)length((float2(fl.xy) + float2(fl.zw)) * uRes);
        min16float m_alpha = saturate(m + (min16float(0.5) - a));
        min16float ghost_w = max(smoothstep(min16float(0.08), min16float(0.22), best_err),
                                 smoothstep(min16float(6.0), min16float(18.0), fb_err) * min16float(0.75));
        min16float sharp_m = smoothstep(min16float(0.32), min16float(0.68), m_alpha);
        min16float final_m = lerp(m_alpha, sharp_m, ghost_w);
        out_col = float3(lerp(best_c1, best_c0, final_m));

        // AMD FidelityFX CAS-inspired Contrast Adaptive Sharpening (~0.15ms GPU, zero ringing!)
        if ((uFlags & 4) != 0) {
            float2 px = 1.0 / uRes;
            float3 n = t1.Sample(samp, saturate(uv1 + float2( 0.0, -px.y))).rgb;
            float3 s = t1.Sample(samp, saturate(uv1 + float2( 0.0,  px.y))).rgb;
            float3 w = t1.Sample(samp, saturate(uv1 + float2(-px.x,  0.0))).rgb;
            float3 e = t1.Sample(samp, saturate(uv1 + float2( px.x,  0.0))).rgb;
            float3 mn = min(out_col, min(min(n, s), min(w, e)));
            float3 mx = max(out_col, max(max(n, s), max(w, e)));
            float3 amp = saturate(min(mn, 1.0 - mx) / max(mx, 0.001));
            float3 wt = -0.145 * sqrt(amp);
            out_col = saturate((out_col + (n + s + w + e) * wt) / (1.0 + 4.0 * wt));
        }
    }

    // Crisp 2px vertical divider line in Split-Screen Comparison Mode (Left=NPU FG, Right=RAW)
    if (uSplit != 0 && abs(i.pos.x - uRes.x * 0.5) < 1.5) {
        out_col = float3(0.20, 0.90, 1.0);
    }
    if (i.pos.x < 286.0 && i.pos.y < 275.0) {
        if (uShowFps != 0) { out_col = draw_fps_hud(out_col, i.pos.xy); }
        if ((uFlags & 8) != 0) { out_col = draw_frametime_graph(out_col, i.pos.xy); }
        if (uMenuOpen != 0) { out_col = draw_menu_hud(out_col, i.pos.xy); }
    }
    return float4(out_col, 1.0);
}
"#;

#[repr(C)]
struct ParamsCB {
    res: [f32; 2],
    mode: i32,
    show_fps: i32,
    real_fps: i32,
    out_fps: i32,
    alpha: f32,
    mode_idx: i32,
    split_mode: i32,
    menu_open: i32,
    menu_sel: i32,
    flags: i32,
    graph: [f32; 64],
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize), // 100% touch-through & click-through!
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_SETCURSOR => {
            SetCursor(None);
            LRESULT(1)
        }
        WM_TRAYICON => {
            let ev = (lparam.0 as u32) & 0xFFFF;
            if ev == WM_LBUTTONUP || ev == WM_LBUTTONDBLCLK {
                PENDING_ACTION.store(1, Ordering::Relaxed);
            } else if ev == WM_RBUTTONUP {
                if let Ok(hmenu) = CreatePopupMenu() {
                    let _ = AppendMenuW(hmenu, MF_STRING, IDM_TRAY_TOGGLE, w!("Toggle FG (View+R3)"));
                    let _ = AppendMenuW(hmenu, MF_STRING, IDM_TRAY_MENU, w!("Open Menu (View+Menu)"));
                    let boot_flags = MF_STRING | if AUTOSTART_STATE.load(Ordering::Relaxed) { MF_CHECKED } else { MF_UNCHECKED };
                    let _ = AppendMenuW(hmenu, boot_flags, IDM_TRAY_BOOT, w!("Start at Windows Boot"));
                    let _ = AppendMenuW(hmenu, MF_SEPARATOR, 0, None);
                    let _ = AppendMenuW(hmenu, MF_STRING, IDM_TRAY_QUIT, w!("Quit NPU-FG"));
                    let mut pt = POINT::default();
                    let _ = GetCursorPos(&mut pt);
                    let _ = SetForegroundWindow(hwnd);
                    let _ = TrackPopupMenu(hmenu, TPM_BOTTOMALIGN | TPM_LEFTALIGN, pt.x, pt.y, 0, hwnd, None);
                    let _ = PostMessageW(hwnd, WM_NULL, WPARAM(0), LPARAM(0));
                    let _ = DestroyMenu(hmenu);
                }
            }
            LRESULT(0)
        }
        WM_COMMAND => {
            match (wparam.0 & 0xFFFF) as usize {
                IDM_TRAY_TOGGLE => PENDING_ACTION.store(1, Ordering::Relaxed),
                IDM_TRAY_MENU => PENDING_ACTION.store(6, Ordering::Relaxed),
                IDM_TRAY_BOOT => PENDING_ACTION.store(7, Ordering::Relaxed),
                IDM_TRAY_QUIT => PENDING_ACTION.store(4, Ordering::Relaxed),
                _ => {}
            }
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn load_app_icon() -> HICON {
    unsafe {
        if let Ok(hinst) = GetModuleHandleW(None) {
            if let Ok(ic) = LoadIconW(hinst, PCWSTR(1 as *const u16)) {
                return ic;
            }
        }
        LoadIconW(None, IDI_APPLICATION).unwrap_or_default()
    }
}

fn add_tray_icon(hwnd: HWND) {
    unsafe {
        let mut nid = NOTIFYICONDATAW::default();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = WM_TRAYICON;
        nid.hIcon = load_app_icon();
        let tip: Vec<u16> = "NPU FrameGen (XDNA 2) - View+Menu / View+R3".encode_utf16().collect();
        let n = tip.len().min(nid.szTip.len() - 1);
        nid.szTip[..n].copy_from_slice(&tip[..n]);
        let _ = Shell_NotifyIconW(NIM_ADD, &nid);
    }
}

fn remove_tray_icon(hwnd: HWND) {
    unsafe {
        let mut nid = NOTIFYICONDATAW::default();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
    }
}

fn app_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn find_ort_dll(base_dir: &Path) -> String {
    let candidates = [
        base_dir.join("onnxruntime.dll"),
        base_dir.join(r".venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"),
    ];
    for c in &candidates {
        if c.exists() {
            return c.to_string_lossy().into_owned();
        }
    }
    "onnxruntime.dll".to_string()
}

fn find_vitis_ep_dll(base_dir: &Path) -> String {
    let local = base_dir.join("onnxruntime_vitisai_ep.dll");
    if local.exists() {
        return local.to_string_lossy().into_owned();
    }
    // Dynamically discover latest installed Microsoft.WinML.AMD.NPU.EP.Framework* in WindowsApps
    if let Ok(entries) = std::fs::read_dir(r"C:\Program Files\WindowsApps") {
        let mut matches: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|s| s.starts_with("Microsoft.WinML.AMD.NPU.EP.Framework"))
                    .unwrap_or(false)
            })
            .collect();
        matches.sort();
        for dir in matches.into_iter().rev() {
            let dll = dir.join(r"ExecutionProvider\onnxruntime_vitisai_ep.dll");
            if dll.exists() {
                return dll.to_string_lossy().into_owned();
            }
        }
    }
    // Fallback via Get-AppxPackage (works even when WindowsApps directory listing is restricted)
    use std::os::windows::process::CommandExt;
    if let Ok(out) = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "(Get-AppxPackage -AllUsers | Where-Object { $_.Name -like '*WinML.AMD.NPU*' } | Sort-Object Version -Descending | Select-Object -First 1).InstallLocation",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    {
        let loc = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !loc.is_empty() {
            let dll = PathBuf::from(loc).join(r"ExecutionProvider\onnxruntime_vitisai_ep.dll");
            if dll.exists() {
                return dll.to_string_lossy().into_owned();
            }
        }
    }
    r"C:\Program Files\WindowsApps\Microsoft.WinML.AMD.NPU.EP.Framework.2_2.1000.81.0_x64__8wekyb3d8bbwe\ExecutionProvider\onnxruntime_vitisai_ep.dll".to_string()
}

fn compile_shader(entry: PCSTR, target: PCSTR) -> Vec<u8> {
    unsafe {
        let mut blob = None;
        let mut err = None;
        let hr = D3DCompile(
            HLSL_SRC.as_ptr() as *const c_void,
            HLSL_SRC.len(),
            None, None, None,
            entry, target, 1u32 << 15, 0, // D3DCOMPILE_OPTIMIZATION_LEVEL3
            &mut blob, Some(&mut err),
        );
        if hr.is_err() {
            if let Some(e) = err {
                let s = std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize());
                panic!("HLSL compile error: {}", String::from_utf8_lossy(s));
            }
            panic!("HLSL compile failed: {:?}", hr);
        }
        let b = blob.unwrap();
        std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec()
    }
}

fn create_overlay_hwnd(w: i32, h: i32) -> HWND {
    unsafe {
        let hinst = GetModuleHandleW(None).unwrap();
        let cls = w!("NPU_FG_DX11_CLS");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: hinst.into(),
            hIcon: load_app_icon(),
            lpszClassName: cls,
            ..Default::default()
        };
        RegisterClassW(&wc);
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            cls,
            w!("NPU_FrameGen_XDNA2"),
            WS_POPUP | WS_VISIBLE,
            0, 0, w, h,
            None, None, hinst, None,
        ).expect("CreateWindowExW failed");
        let _ = SetLayeredWindowAttributes(hwnd, COLORREF(0), 255, LWA_ALPHA);
        let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
        let _ = SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW);
        hwnd
    }
}

struct NpuResult {
    frame_id: u64,
    ready: bool,
    scene_cut: bool,
    is_static: bool,
    bgra_recycled: Vec<u8>,
    flow_i16: Vec<i16>,
    mask_u8: Vec<u8>,
    npu_ms: f64,
}

const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
const CREATE_NO_WINDOW: u32 = 0x08000000;

fn cfg_path() -> PathBuf {
    app_dir().join("npu_fg.cfg")
}

fn autostart_vbs_path() -> PathBuf {
    app_dir().join("run_autostart.vbs")
}

fn is_autostart_enabled() -> bool {
    use std::os::windows::process::CommandExt;
    std::process::Command::new("reg.exe")
        .args(["query", RUN_KEY, "/v", "NPU_FG"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn set_autostart(enable: bool) -> bool {
    use std::os::windows::process::CommandExt;
    if enable {
        let exe = std::env::current_exe().unwrap_or_else(|_| app_dir().join("npu_fg.exe"));
        let vbs = autostart_vbs_path();
        let vbs_content = format!(
            "CreateObject(\"WScript.Shell\").Run \"\"\"{}\"\" --start-hidden\", 0, False\r\n",
            exe.to_string_lossy()
        );
        let _ = std::fs::write(&vbs, vbs_content);
        let val = format!("wscript.exe \"{}\"", vbs.to_string_lossy());
        let _ = std::process::Command::new("reg.exe")
            .args(["add", RUN_KEY, "/v", "NPU_FG", "/t", "REG_SZ", "/d", &val, "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
    } else {
        let _ = std::process::Command::new("reg.exe")
            .args(["delete", RUN_KEY, "/v", "NPU_FG", "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
    }
    is_autostart_enabled()
}

#[derive(Clone, Copy, Debug)]
struct ProfileCfg {
    mode_idx: i32,
    cas_sharp: bool,
    show_graph: bool,
    show_fps: i32,
    use_b1: bool,
}

fn profiles_path() -> PathBuf {
    app_dir().join("npu_fg_profiles.ini")
}

fn load_profiles() -> BTreeMap<String, ProfileCfg> {
    let mut map = BTreeMap::new();
    let Ok(txt) = std::fs::read_to_string(profiles_path()) else {
        return map;
    };
    let mut cur_key: Option<String> = None;
    let mut cur_cfg = ProfileCfg {
        mode_idx: 0,
        cas_sharp: false,
        show_graph: true,
        show_fps: 1,
        use_b1: false,
    };
    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') && line.len() > 2 {
            if let Some(k) = cur_key.take() {
                map.insert(k, cur_cfg);
            }
            cur_key = Some(line[1..line.len() - 1].trim().to_ascii_lowercase());
            cur_cfg = ProfileCfg {
                mode_idx: 0,
                cas_sharp: false,
                show_graph: true,
                show_fps: 1,
                use_b1: false,
            };
        } else if let Some((k, v)) = line.split_once('=') {
            let n = v.trim().parse::<i32>().unwrap_or(0);
            match k.trim() {
                "mode_idx" => cur_cfg.mode_idx = n.clamp(0, 4),
                "cas_sharp" => cur_cfg.cas_sharp = n != 0,
                "show_graph" => cur_cfg.show_graph = n != 0,
                "show_fps" => cur_cfg.show_fps = if n != 0 { 1 } else { 0 },
                "use_b1" => cur_cfg.use_b1 = n != 0,
                _ => {}
            }
        }
    }
    if let Some(k) = cur_key {
        map.insert(k, cur_cfg);
    }
    map
}

fn save_profiles(profiles: &BTreeMap<String, ProfileCfg>) {
    let mut out = String::from("# NPU-FG Per-Game Auto-Profiles (managed automatically)\n");
    for (exe, cfg) in profiles {
        out.push_str(&format!(
            "\n[{exe}]\nmode_idx={}\ncas_sharp={}\nshow_graph={}\nshow_fps={}\nuse_b1={}\n",
            cfg.mode_idx,
            if cfg.cas_sharp { 1 } else { 0 },
            if cfg.show_graph { 1 } else { 0 },
            cfg.show_fps,
            if cfg.use_b1 { 1 } else { 0 },
        ));
    }
    let _ = std::fs::write(profiles_path(), out);
}

fn get_foreground_game_exe() -> Option<String> {
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            return None;
        }
        let mut pid: u32 = 0;
        GetWindowThreadProcessId(fg, Some(&mut pid));
        if pid == 0 {
            return None;
        }
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 512];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len).is_ok();
        let _ = CloseHandle(h);
        if !ok || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        let exe = Path::new(&full).file_name()?.to_string_lossy().to_ascii_lowercase();
        const IGNORED: &[&str] = &[
            "npu_fg.exe",
            "explorer.exe",
            "searchhost.exe",
            "shellexperiencehost.exe",
            "startmenuexperiencehost.exe",
            "applicationframehost.exe",
            "textinputhost.exe",
            "taskmgr.exe",
            "lockapp.exe",
            "dwm.exe",
            "armourycrate.exe",
            "armourycrate.usersessionhelper.exe",
            "acse.exe",
        ];
        if IGNORED.contains(&exe.as_str()) {
            return None;
        }
        Some(exe)
    }
}

fn save_cfg(mode_idx: i32, cas_sharp: bool, show_graph: bool, show_fps: i32, use_b1: bool) {
    let txt = format!(
        "mode_idx={mode_idx}\ncas_sharp={}\nshow_graph={}\nshow_fps={show_fps}\nuse_b1={}\n",
        if cas_sharp { 1 } else { 0 },
        if show_graph { 1 } else { 0 },
        if use_b1 { 1 } else { 0 },
    );
    let _ = std::fs::write(cfg_path(), txt);
}

fn load_cfg(mode_idx: &mut i32, cas_sharp: &mut bool, show_graph: &mut bool, show_fps: &mut i32, use_b1: &mut bool) {
    if let Ok(txt) = std::fs::read_to_string(cfg_path()) {
        for line in txt.lines() {
            if let Some((k, v)) = line.split_once('=') {
                let n = v.trim().parse::<i32>().unwrap_or(0);
                match k.trim() {
                    "mode_idx" => *mode_idx = n.clamp(0, 4),
                    "cas_sharp" => *cas_sharp = n != 0,
                    "show_graph" => *show_graph = n != 0,
                    "show_fps" => *show_fps = if n != 0 { 1 } else { 0 },
                    "use_b1" => *use_b1 = n != 0,
                    _ => {}
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut duration_s: f64 = 0.0;
    let mut show_fps: i32 = 1;
    let mut mode_idx: i32 = 0; // 0=2X, 1=3X, 2=A72, 3=A90, 4=A120
    let mut cas_sharp: bool = false;
    let mut show_graph: bool = true;
    let mut autostart_on: bool = is_autostart_enabled();
    AUTOSTART_STATE.store(autostart_on, Ordering::Relaxed);
    let mut start_hidden: bool = false;
    let mut stats_out = String::new();
    let mut ready_file = String::new();

    let mut use_b1_init: bool = false;
    load_cfg(&mut mode_idx, &mut cas_sharp, &mut show_graph, &mut show_fps, &mut use_b1_init);
    USE_BLOCK1.store(use_b1_init, Ordering::Relaxed);

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--duration" if i + 1 < args.len() => { duration_s = args[i + 1].parse().unwrap_or(0.0); i += 1; }
            "--mult" if i + 1 < args.len() => {
                let m = args[i + 1].parse::<i32>().unwrap_or(2);
                mode_idx = if m == 3 { 1 } else { 0 };
                i += 1;
            }
            "--start-hidden" => { start_hidden = true; }
            "--no-badge" | "--no-fps" => { show_fps = 0; }
            "--stats" if i + 1 < args.len() => { stats_out = args[i + 1].clone(); i += 1; }
            "--ready" if i + 1 < args.len() => { ready_file = args[i + 1].clone(); i += 1; }
            _ => {}
        }
        i += 1;
    }

    unsafe {
        let _ = SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE);
        let _ = SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        timeBeginPeriod(1);
    }

    // 1. Spawn dedicated XDNA 2 NPU Worker Thread with frame_id tagging & recycled compact buffers
    let (tx_in, rx_in) = mpsc::sync_channel::<(u64, Vec<u8>, Vec<i16>, Vec<u8>)>(1);
    let (tx_out, rx_out) = mpsc::sync_channel::<NpuResult>(1);
    let (tx_init, rx_init) = mpsc::sync_channel::<Result<(), String>>(1);

    let base_dir = app_dir();
    let ort_dll = find_ort_dll(&base_dir);
    let vitis_dll = find_vitis_ep_dll(&base_dir);
    let enc_model = base_dir.join("rife_encode_384x224_ctx.onnx").to_string_lossy().into_owned();
    let b0_model = base_dir.join("rife_block0_384x224_ctx.onnx").to_string_lossy().into_owned();
    let b1_model = base_dir.join("rife_block1_384x224_ctx.onnx").to_string_lossy().into_owned();
    let cache_dir = base_dir.to_string_lossy().into_owned();
    eprintln!("[NPU] Auto-discovered VitisAI EP: {vitis_dll}");

    let npu_thread = std::thread::spawn(move || {
        unsafe { let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST); }
        let t_init = Instant::now();
        let res = NpuFlowEngine::new(
            &ort_dll,
            &vitis_dll,
            &enc_model,
            &b0_model,
            Some(&b1_model),
            &cache_dir,
        );
        let mut npu = match res {
            Ok(e) => {
                eprintln!("[NPU] Pre-compiled XDNA 2 EP Context (enc+b0+b1 native 192x112) ready in {:.2}s!", t_init.elapsed().as_secs_f64());
                let _ = tx_init.send(Ok(()));
                e
            }
            Err(err) => {
                let _ = tx_init.send(Err(err));
                return;
            }
        };
        while let Ok((frame_id, bgra, mut flow_buf, mut mask_buf)) = rx_in.recv() {
            let t0 = Instant::now();
            let ready = npu.process_frame(&bgra, ENC_W * 4, USE_BLOCK1.load(Ordering::Relaxed)).unwrap_or(false);
            let npu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ready && !npu.last_is_static {
                for (dst, &src) in flow_buf.iter_mut().zip(npu.flow_uv.iter()) {
                    *dst = (src.clamp(-1.0, 1.0) * 32767.0) as i16;
                }
                for (dst, &src) in mask_buf.iter_mut().zip(npu.mask.iter()) {
                    *dst = (src.clamp(0.0, 1.0) * 255.0) as u8;
                }
            }
            let msg = NpuResult {
                frame_id,
                ready,
                scene_cut: npu.last_scene_cut,
                is_static: npu.last_is_static,
                bgra_recycled: bgra,
                flow_i16: flow_buf,
                mask_u8: mask_buf,
                npu_ms,
            };
            if tx_out.send(msg).is_err() {
                break;
            }
        }
    });
    rx_init.recv().unwrap().expect("Failed to init XDNA 2 NPU engine");

    // 2. Create D3D11 Device + DXGI Desktop Duplication (keep adapter for clean re-enum on mode switch!)
    let (device, ctx, adapter, mut dup, mut width, mut height) = unsafe {
        let mut dev = None;
        let mut ctx = None;
        let fl = [D3D_FEATURE_LEVEL_11_0];
        D3D11CreateDevice(
            None, D3D_DRIVER_TYPE_HARDWARE, None,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_SINGLETHREADED,
            Some(&fl), D3D11_SDK_VERSION,
            Some(&mut dev), None, Some(&mut ctx),
        ).expect("D3D11CreateDevice failed");
        let dev = dev.unwrap();
        let ctx = ctx.unwrap();

        let dxgi_dev: IDXGIDevice = dev.cast().unwrap();
        let _ = dxgi_dev.SetGPUThreadPriority(0); // Normal GPU priority: zero preemption of game DX12 queues!
        if let Ok(dxgi_dev1) = dev.cast::<IDXGIDevice1>() {
            let _ = dxgi_dev1.SetMaximumFrameLatency(1);
        }
        let adapter: IDXGIAdapter = dxgi_dev.GetAdapter().unwrap();
        let output: IDXGIOutput = adapter.EnumOutputs(0).unwrap();
        let output1: IDXGIOutput1 = output.cast().unwrap();
        let desc = output.GetDesc().unwrap();
        let w = (desc.DesktopCoordinates.right - desc.DesktopCoordinates.left) as u32;
        let h = (desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top) as u32;
        let dup = output1.DuplicateOutput(&dev).expect("DuplicateOutput failed");
        (dev, ctx, adapter, Some(dup), w, h)
    };
    eprintln!("[DX11] Desktop Duplication ready: {width}x{height}");

    // 3. Create Borderless Topmost Flip-Model DX11 SwapChain with VRR/FreeSync (ALLOW_TEARING on 3 buffers)
    let hwnd = create_overlay_hwnd(width as i32, height as i32);
    add_tray_icon(hwnd);
    let (swap_chain, mut rtv_back, sc_flags, present_flags) = unsafe {
        let dxgi_dev: IDXGIDevice = device.cast().unwrap();
        let adapter: IDXGIAdapter = dxgi_dev.GetAdapter().unwrap();
        let factory: IDXGIFactory2 = adapter.GetParent().unwrap();

        let allow_tearing = factory.cast::<IDXGIFactory5>().ok().map(|f5| {
            let mut supported: u32 = 0;
            let hr = f5.CheckFeatureSupport(
                DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                &mut supported as *mut u32 as *mut c_void,
                std::mem::size_of::<u32>() as u32,
            );
            hr.is_ok() && supported != 0
        }).unwrap_or(false);

        let sc_flags = if allow_tearing { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32 } else { 0 };
        let p_flags = if allow_tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) };

        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 3,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            Flags: sc_flags,
            ..Default::default()
        };
        let sc = factory.CreateSwapChainForHwnd(&device, hwnd, &sc_desc, None, None).expect("CreateSwapChainForHwnd failed");
        let bb: ID3D11Texture2D = sc.GetBuffer(0).unwrap();
        let mut rtv = None;
        device.CreateRenderTargetView(&bb, None, Some(&mut rtv)).unwrap();
        eprintln!("[DX11] SwapChain ready (BufferCount=3, VRR/ALLOW_TEARING={allow_tearing})");
        (sc, rtv.unwrap(), sc_flags, p_flags)
    };

    // 4. Shaders, Sampler, Constant Buffer, Textures
    let (vs, ps_down, ps_copy, ps_refine, ps_warp, sampler, cb) = unsafe {
        let vs_b = compile_shader(s!("vs_main"), s!("vs_5_0"));
        let pd_b = compile_shader(s!("ps_downscale"), s!("ps_5_0"));
        let pc_b = compile_shader(s!("ps_copy"), s!("ps_5_0"));
        let pr_b = compile_shader(s!("ps_refine_flow"), s!("ps_5_0"));
        let pw_b = compile_shader(s!("ps_warp"), s!("ps_5_0"));
        let mut vs = None; let mut pd = None; let mut pc = None; let mut pr = None; let mut pw = None;
        device.CreateVertexShader(&vs_b, None, Some(&mut vs)).unwrap();
        device.CreatePixelShader(&pd_b, None, Some(&mut pd)).unwrap();
        device.CreatePixelShader(&pc_b, None, Some(&mut pc)).unwrap();
        device.CreatePixelShader(&pr_b, None, Some(&mut pr)).unwrap();
        device.CreatePixelShader(&pw_b, None, Some(&mut pw)).unwrap();

        let s_desc = D3D11_SAMPLER_DESC {
            Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
            ..Default::default()
        };
        let mut samp = None;
        device.CreateSamplerState(&s_desc, Some(&mut samp)).unwrap();

        let cb_desc = D3D11_BUFFER_DESC {
            ByteWidth: std::mem::size_of::<ParamsCB>() as u32,
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            ..Default::default()
        };
        let mut cb = None;
        device.CreateBuffer(&cb_desc, None, Some(&mut cb)).unwrap();
        (vs.unwrap(), pd.unwrap(), pc.unwrap(), pr.unwrap(), pw.unwrap(), samp.unwrap(), cb.unwrap())
    };

    let make_tex = |w: u32, h: u32, fmt: DXGI_FORMAT, bind: u32, usage: D3D11_USAGE, cpu: u32| -> ID3D11Texture2D {
        unsafe {
            let td = D3D11_TEXTURE2D_DESC {
                Width: w, Height: h, MipLevels: 1, ArraySize: 1, Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: usage, BindFlags: bind, CPUAccessFlags: cpu, MiscFlags: 0,
            };
            let mut t = None;
            device.CreateTexture2D(&td, None, Some(&mut t)).unwrap();
            t.unwrap()
        }
    };

    // 4-texture GPU ring + double-buffered staging (exact temporal alignment, 1 full frame less latency!):
    // t0 = F_{k-3}, t1 = F_{k-2} (matches NPU flow(F_{k-3}->F_{k-2})!), t2 = F_{k-1}, t3 = F_k
    let mut t0 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
    let mut t1 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
    let mut t2 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
    let mut t3 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
    let mut srv0 = unsafe { let mut s = None; device.CreateShaderResourceView(&t0, None, Some(&mut s)).unwrap(); s.unwrap() };
    let mut srv1 = unsafe { let mut s = None; device.CreateShaderResourceView(&t1, None, Some(&mut s)).unwrap(); s.unwrap() };
    let mut srv2 = unsafe { let mut s = None; device.CreateShaderResourceView(&t2, None, Some(&mut s)).unwrap(); s.unwrap() };
    let mut srv3 = unsafe { let mut s = None; device.CreateShaderResourceView(&t3, None, Some(&mut s)).unwrap(); s.unwrap() };

    let tex_down = make_tex(ENC_W as u32, ENC_H as u32, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_RENDER_TARGET.0 as u32, D3D11_USAGE_DEFAULT, 0);
    let rtv_down = unsafe { let mut r = None; device.CreateRenderTargetView(&tex_down, None, Some(&mut r)).unwrap(); r.unwrap() };
    // Double-buffered staging ring (reads copy submitted 1 frame ago -> zero-stall + 1 frame lower latency!)
    let mut stage_read = make_tex(ENC_W as u32, ENC_H as u32, DXGI_FORMAT_B8G8R8A8_UNORM, 0, D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ.0 as u32);
    let mut stage_curr = make_tex(ENC_W as u32, ENC_H as u32, DXGI_FORMAT_B8G8R8A8_UNORM, 0, D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ.0 as u32);
    let mut stage_count: u32 = 0;
    let mut has_uploaded_flow: bool = false;
    let mut flow_fresh: bool = false;
    let mut is_idle_static: bool = false;

    let tex_flow = make_tex(FLOW_W as u32, FLOW_H as u32, DXGI_FORMAT_R16G16B16A16_SNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DYNAMIC, D3D11_CPU_ACCESS_WRITE.0 as u32);
    let srv_flow = unsafe { let mut s = None; device.CreateShaderResourceView(&tex_flow, None, Some(&mut s)).unwrap(); s.unwrap() };
    let tex_mask = make_tex(FLOW_W as u32, FLOW_H as u32, DXGI_FORMAT_R8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DYNAMIC, D3D11_CPU_ACCESS_WRITE.0 as u32);
    let srv_mask = unsafe { let mut s = None; device.CreateShaderResourceView(&tex_mask, None, Some(&mut s)).unwrap(); s.unwrap() };

    // Pre-refined half-res flow & mask MRT targets (computed ONCE per real game frame!)
    let mut ref_w = (width / 2).max(ENC_W as u32);
    let mut ref_h = (height / 2).max(ENC_H as u32);
    let mut tex_flow_ref = make_tex(ref_w, ref_h, DXGI_FORMAT_R16G16B16A16_SNORM, (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32, D3D11_USAGE_DEFAULT, 0);
    let mut rtv_flow_ref = unsafe { let mut r = None; device.CreateRenderTargetView(&tex_flow_ref, None, Some(&mut r)).unwrap(); r.unwrap() };
    let mut srv_flow_ref = unsafe { let mut s = None; device.CreateShaderResourceView(&tex_flow_ref, None, Some(&mut s)).unwrap(); s.unwrap() };
    let mut tex_mask_ref = make_tex(ref_w, ref_h, DXGI_FORMAT_R8_UNORM, (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32, D3D11_USAGE_DEFAULT, 0);
    let mut rtv_mask_ref = unsafe { let mut r = None; device.CreateRenderTargetView(&tex_mask_ref, None, Some(&mut r)).unwrap(); r.unwrap() };
    let mut srv_mask_ref = unsafe { let mut s = None; device.CreateShaderResourceView(&tex_mask_ref, None, Some(&mut s)).unwrap(); s.unwrap() };

    if !ready_file.is_empty() {
        let _ = std::fs::write(&ready_file, "READY\n");
    }

    let mut vp_full = D3D11_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: width as f32, Height: height as f32, MinDepth: 0.0, MaxDepth: 1.0 };
    let vp_down = D3D11_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: ENC_W as f32, Height: ENC_H as f32, MinDepth: 0.0, MaxDepth: 1.0 };
    let mut vp_ref = D3D11_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: ref_w as f32, Height: ref_h as f32, MinDepth: 0.0, MaxDepth: 1.0 };

    let t_start = Instant::now();
    let mut last_cap = t_start;
    let mut last_present = t_start;
    let mut pair_start = t_start;
    let mut next_adaptive_tick = t_start;
    let mut last_scene_cut: bool = false;
    let mut ema_dt_s: f64 = 1.0 / 45.0;
    let mut real_frames: u64 = 0;
    let mut out_frames: u64 = 0;
    let mut fps_win_t = t_start;
    let mut fps_win_real: u64 = 0;
    let mut fps_win_out: u64 = 0;
    let mut disp_real_fps: i32 = 0;
    let mut disp_out_fps: i32 = 0;
    let mut npu_ms_sum: f64 = 0.0;
    let mut gpu_ms_sum: f64 = 0.0;
    let mut npu_runs: u64 = 0;
    let mut in_flight: bool = false;
    let mut bgra_pool = vec![0u8; ENC_W * ENC_H * 4];
    let mut flow_pool = vec![0i16; FLOW_H * FLOW_W * 4];
    let mut mask_pool = vec![128u8; FLOW_H * FLOW_W];
    let mut active: bool = !start_hidden;
    let mut window_shown: bool = !start_hidden;
    if start_hidden {
        unsafe { let _ = ShowWindow(hwnd, SW_HIDE); }
    }
    let mut split_mode: bool = false;
    let mut menu_open: bool = false;
    let mut menu_sel: i32 = 0;
    let mut graph_ring: [f32; 64] = [11.1; 64];
    let mut last_toggle_t = t_start - Duration::from_secs(1);
    let mut last_nav_t = t_start - Duration::from_secs(1);
    let mut prev_pad_combo: bool = false;
    let mut prev_menu_combo: bool = false;
    let mut warmup_frames: u32 = 0;
    let mut rumble_until: Option<Instant> = None;
    let mut profiles = load_profiles();
    let mut current_game_exe: Option<String> = None;
    let mut last_profile_poll = t_start - Duration::from_secs(2);

    let persist_settings = |profiles: &mut BTreeMap<String, ProfileCfg>,
                            current_game_exe: &Option<String>,
                            mode_idx: i32,
                            cas_sharp: bool,
                            show_graph: bool,
                            show_fps: i32,
                            use_b1: bool| {
        save_cfg(mode_idx, cas_sharp, show_graph, show_fps, use_b1);
        if let Some(exe) = current_game_exe {
            profiles.insert(
                exe.clone(),
                ProfileCfg { mode_idx, cas_sharp, show_graph, show_fps, use_b1 },
            );
            save_profiles(profiles);
        }
    };

    let pulse_rumble = |rumble_until: &mut Option<Instant>, strength: u16| {
        unsafe {
            let vib = XINPUT_VIBRATION { wLeftMotorSpeed: strength, wRightMotorSpeed: strength / 2 };
            let _ = XInputSetState(0, &vib);
        }
        *rumble_until = Some(Instant::now() + Duration::from_millis(55));
    };

    // Windows 11 High-Resolution Waitable Timer (~0.5ms precision, 0.0% CPU spin wattage!)
    let hi_timer = unsafe {
        CreateWaitableTimerExW(None, None, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, 0x001F0003).ok()
    };

    let sleep_hr = |dur: Duration| {
        if let Some(h) = hi_timer {
            let due_100ns = -((dur.as_nanos() / 100).max(1) as i64);
            unsafe {
                if SetWaitableTimer(h, &due_100ns, 0, None, None, false).is_ok() {
                    WaitForSingleObject(h, INFINITE);
                    return;
                }
            }
        }
        std::thread::sleep(dur);
    };

    let wait_until = |target: Instant| {
        let rem = target.saturating_duration_since(Instant::now());
        if rem > Duration::from_micros(600) {
            sleep_hr(rem - Duration::from_micros(300));
        }
        while Instant::now() < target {
            std::hint::spin_loop();
        }
    };

    // Install Low-Level Keyboard Hook (catches 100% of Armoury Crate macros & keyboard shortcuts BEFORE any game!)
    let ll_hook = unsafe {
        let h = SetWindowsHookExW(WH_KEYBOARD_LL, Some(ll_kbd_proc), None, 0).ok();
        eprintln!("[NPU-FG] WH_KEYBOARD_LL hook installed={}", h.is_some());
        h
    };

    eprintln!("[NPU-FG] v3.0 LIVE (mode={mode_idx}, hidden={start_hidden}, View+Menu=menu, View+R3=toggle) for {duration_s}s at {width}x{height}!");

    let mut should_quit = false;
    loop {
        if should_quit || (duration_s > 0.0 && t_start.elapsed().as_secs_f64() >= duration_s) {
            break;
        }

        // Per-Game Auto-Profiles: poll foreground window .exe once per second (<0.02ms)
        if last_profile_poll.elapsed() >= Duration::from_secs(1) {
            last_profile_poll = Instant::now();
            if let Some(exe) = get_foreground_game_exe() {
                if current_game_exe.as_deref() != Some(exe.as_str()) {
                    if let Some(&prof) = profiles.get(&exe) {
                        mode_idx = prof.mode_idx;
                        cas_sharp = prof.cas_sharp;
                        show_graph = prof.show_graph;
                        show_fps = prof.show_fps;
                        USE_BLOCK1.store(prof.use_b1, Ordering::Relaxed);
                        eprintln!(
                            "[NPU-FG] Loaded profile [{exe}]: mode={mode_idx} b1={} sharp={cas_sharp} graph={show_graph} fps={show_fps}",
                            prof.use_b1
                        );
                    } else {
                        eprintln!("[NPU-FG] Active game [{exe}] (using global defaults)");
                    }
                    current_game_exe = Some(exe);
                }
            }
        }
        // Pump Win32 messages (keeps WH_KEYBOARD_LL responsive!)
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        // Stop gamepad rumble after 55ms pulse
        if let Some(t_end) = rumble_until {
            if Instant::now() >= t_end {
                unsafe {
                    let vib = XINPUT_VIBRATION { wLeftMotorSpeed: 0, wRightMotorSpeed: 0 };
                    let _ = XInputSetState(0, &vib);
                }
                rumble_until = None;
            }
        }

        // Native XInput gamepad controls:
        //   View + Menu(Start) = toggle In-Game Menu!
        //   View + R3          = quick toggle FG ON/OFF
        //   When Menu OPEN: DPad Up/Down = select row, Left/Right/A = toggle value, B = close menu
        //   When Menu CLOSED: View + DPad Up/Down = 3x / 2x
        unsafe {
            let mut st = XINPUT_STATE::default();
            if XInputGetState(0, &mut st) == 0 {
                let btns = st.Gamepad.wButtons.0;
                let back = (btns & XINPUT_GAMEPAD_BACK.0) != 0;
                let start = (btns & XINPUT_GAMEPAD_START.0) != 0;
                let r3 = (btns & XINPUT_GAMEPAD_RIGHT_THUMB.0) != 0;
                let up = (btns & XINPUT_GAMEPAD_DPAD_UP.0) != 0;
                let down = (btns & XINPUT_GAMEPAD_DPAD_DOWN.0) != 0;
                let left = (btns & XINPUT_GAMEPAD_DPAD_LEFT.0) != 0;
                let right = (btns & XINPUT_GAMEPAD_DPAD_RIGHT.0) != 0;
                let btn_a = (btns & XINPUT_GAMEPAD_A.0) != 0;
                let btn_b = (btns & XINPUT_GAMEPAD_B.0) != 0;

                if back && start {
                    if !prev_menu_combo {
                        PENDING_ACTION.store(6, Ordering::Relaxed);
                        prev_menu_combo = true;
                    }
                } else {
                    prev_menu_combo = false;
                }

                if back && r3 {
                    if !prev_pad_combo {
                        PENDING_ACTION.store(1, Ordering::Relaxed);
                        prev_pad_combo = true;
                    }
                } else {
                    prev_pad_combo = false;
                }

                if menu_open {
                    if last_nav_t.elapsed() > Duration::from_millis(180) {
                        if up {
                            menu_sel = (menu_sel + 7) % 8;
                            last_nav_t = Instant::now();
                            pulse_rumble(&mut rumble_until, 12000);
                        } else if down {
                            menu_sel = (menu_sel + 1) % 8;
                            last_nav_t = Instant::now();
                            pulse_rumble(&mut rumble_until, 12000);
                        } else if left || right || btn_a {
                            last_nav_t = Instant::now();
                            pulse_rumble(&mut rumble_until, 22000);
                            match menu_sel {
                                0 => { mode_idx = if left { (mode_idx + 4) % 5 } else { (mode_idx + 1) % 5 }; }
                                1 => {
                                    let nxt = !USE_BLOCK1.load(Ordering::Relaxed);
                                    USE_BLOCK1.store(nxt, Ordering::Relaxed);
                                    eprintln!("[NPU-FG] Flow={}", if nxt { "B0+B1" } else { "B0" });
                                }
                                2 => { cas_sharp = !cas_sharp; }
                                3 => { split_mode = !split_mode; }
                                4 => { show_graph = !show_graph; }
                                5 => { show_fps = if show_fps != 0 { 0 } else { 1 }; }
                                6 => {
                                    autostart_on = set_autostart(!autostart_on);
                                    AUTOSTART_STATE.store(autostart_on, Ordering::Relaxed);
                                }
                                7 => { PENDING_ACTION.store(1, Ordering::Relaxed); }
                                _ => {}
                            }
                            persist_settings(
                                &mut profiles,
                                &current_game_exe,
                                mode_idx,
                                cas_sharp,
                                show_graph,
                                show_fps,
                                USE_BLOCK1.load(Ordering::Relaxed),
                            );
                        } else if btn_b {
                            menu_open = false;
                            last_nav_t = Instant::now();
                            if !active {
                                window_shown = false;
                                let _ = ShowWindow(hwnd, SW_HIDE);
                            }
                        }
                    }
                } else {
                    if back && up && mode_idx != 1 { PENDING_ACTION.store(3, Ordering::Relaxed); }
                    if back && down && mode_idx != 0 { PENDING_ACTION.store(2, Ordering::Relaxed); }
                }
            }
        }

        // Dispatch pending hotkey / gamepad action
        let act = PENDING_ACTION.swap(0, Ordering::Relaxed);
        match act {
            1 => {
                if last_toggle_t.elapsed() > Duration::from_millis(300) {
                    active = !active;
                    last_toggle_t = Instant::now();
                    pulse_rumble(&mut rumble_until, if active { 26000 } else { 14000 });
                    if !active && !menu_open {
                        window_shown = false;
                        unsafe { let _ = ShowWindow(hwnd, SW_HIDE); }
                    } else if active {
                        window_shown = false;
                        warmup_frames = 3;
                        unsafe {
                            if !menu_open { let _ = ShowWindow(hwnd, SW_HIDE); }
                            dup = None;
                            if let Ok(out) = adapter.EnumOutputs(0) {
                                if let Ok(o1) = out.cast::<IDXGIOutput1>() {
                                    if let Ok(new_dup) = o1.DuplicateOutput(&device) { dup = Some(new_dup); }
                                }
                            }
                        }
                    }
                    eprintln!("[NPU-FG] Toggled active={active}");
                }
            }
            2 => {
                mode_idx = 0;
                pulse_rumble(&mut rumble_until, 18000);
                persist_settings(&mut profiles, &current_game_exe, mode_idx, cas_sharp, show_graph, show_fps, USE_BLOCK1.load(Ordering::Relaxed));
                eprintln!("[NPU-FG] Mode=2X");
            }
            3 => {
                mode_idx = 1;
                pulse_rumble(&mut rumble_until, 24000);
                persist_settings(&mut profiles, &current_game_exe, mode_idx, cas_sharp, show_graph, show_fps, USE_BLOCK1.load(Ordering::Relaxed));
                eprintln!("[NPU-FG] Mode=3X");
            }
            4 => { eprintln!("[NPU-FG] Exiting on Ctrl+Alt+Q."); should_quit = true; }
            5 => { split_mode = !split_mode; pulse_rumble(&mut rumble_until, 20000); eprintln!("[NPU-FG] Split={split_mode}"); }
            7 => {
                autostart_on = set_autostart(!autostart_on);
                AUTOSTART_STATE.store(autostart_on, Ordering::Relaxed);
                eprintln!("[NPU-FG] Autostart={autostart_on}");
            }
            6 => {
                if last_toggle_t.elapsed() > Duration::from_millis(250) {
                    menu_open = !menu_open;
                    last_toggle_t = Instant::now();
                    pulse_rumble(&mut rumble_until, 20000);
                    if menu_open && !active {
                        window_shown = false;
                        warmup_frames = 1;
                        unsafe {
                            dup = None;
                            if let Ok(out) = adapter.EnumOutputs(0) {
                                if let Ok(o1) = out.cast::<IDXGIOutput1>() {
                                    if let Ok(new_dup) = o1.DuplicateOutput(&device) { dup = Some(new_dup); }
                                }
                            }
                        }
                    } else if !menu_open && !active {
                        window_shown = false;
                        unsafe { let _ = ShowWindow(hwnd, SW_HIDE); }
                    }
                    eprintln!("[NPU-FG] Menu open={menu_open}");
                }
            }
            _ => {}
        }
        if should_quit {
            break;
        }
        if !active && !menu_open {
            // True 0% GPU/NPU Idle: release Desktop Duplication handle so DWM has zero capture overhead!
            if dup.is_some() {
                dup = None;
            }
            std::thread::sleep(Duration::from_millis(16));
            continue;
        }

        // Update Lossless-Scaling-style FPS counter every 0.5s
        let win_dt = fps_win_t.elapsed().as_secs_f64();
        if win_dt >= 0.5 {
            disp_real_fps = ((fps_win_real as f64) / win_dt).round() as i32;
            disp_out_fps = ((fps_win_out as f64) / win_dt).round() as i32;
            fps_win_t = Instant::now();
            fps_win_real = 0;
            fps_win_out = 0;
        }

        // Acquire next desktop frame: 0ms non-blocking in Adaptive mode so the 72/90/120Hz clock NEVER stalls!
        let is_adaptive = mode_idx >= 2;
        let acq_timeout = if is_adaptive { 0 } else { 6 };
        let acquired = unsafe {
            let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut res: Option<IDXGIResource> = None;
            let hr = if let Some(ref d) = dup {
                d.AcquireNextFrame(acq_timeout, &mut info, &mut res)
            } else {
                Err(DXGI_ERROR_ACCESS_LOST.into())
            };
            if hr.is_ok() {
                let has_new_pixels = info.AccumulatedFrames > 0;
                if has_new_pixels {
                    if let Some(r) = res {
                        let src_tex: ID3D11Texture2D = r.cast().unwrap();
                        let mut sd = D3D11_TEXTURE2D_DESC::default();
                        src_tex.GetDesc(&mut sd);
                        if sd.Width != width || sd.Height != height {
                            eprintln!("[DX11] Resolution changed {}x{} -> {}x{}, resizing SwapChain & ring!", width, height, sd.Width, sd.Height);
                            width = sd.Width;
                            height = sd.Height;
                            t0 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
                            t1 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
                            t2 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
                            t3 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
                            srv0 = { let mut s = None; device.CreateShaderResourceView(&t0, None, Some(&mut s)).unwrap(); s.unwrap() };
                            srv1 = { let mut s = None; device.CreateShaderResourceView(&t1, None, Some(&mut s)).unwrap(); s.unwrap() };
                            srv2 = { let mut s = None; device.CreateShaderResourceView(&t2, None, Some(&mut s)).unwrap(); s.unwrap() };
                            srv3 = { let mut s = None; device.CreateShaderResourceView(&t3, None, Some(&mut s)).unwrap(); s.unwrap() };
                            ctx.OMSetRenderTargets(None, None);
                            drop(rtv_back);
                            let _ = swap_chain.ResizeBuffers(3, width, height, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SWAP_CHAIN_FLAG(sc_flags as i32));
                            let bb: ID3D11Texture2D = swap_chain.GetBuffer(0).unwrap();
                            let mut new_rtv = None;
                            device.CreateRenderTargetView(&bb, None, Some(&mut new_rtv)).unwrap();
                            rtv_back = new_rtv.unwrap();
                            vp_full = D3D11_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: width as f32, Height: height as f32, MinDepth: 0.0, MaxDepth: 1.0 };
                            ref_w = (width / 2).max(ENC_W as u32);
                            ref_h = (height / 2).max(ENC_H as u32);
                            tex_flow_ref = make_tex(ref_w, ref_h, DXGI_FORMAT_R16G16B16A16_SNORM, (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32, D3D11_USAGE_DEFAULT, 0);
                            rtv_flow_ref = { let mut r = None; device.CreateRenderTargetView(&tex_flow_ref, None, Some(&mut r)).unwrap(); r.unwrap() };
                            srv_flow_ref = { let mut s = None; device.CreateShaderResourceView(&tex_flow_ref, None, Some(&mut s)).unwrap(); s.unwrap() };
                            tex_mask_ref = make_tex(ref_w, ref_h, DXGI_FORMAT_R8_UNORM, (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32, D3D11_USAGE_DEFAULT, 0);
                            rtv_mask_ref = { let mut r = None; device.CreateRenderTargetView(&tex_mask_ref, None, Some(&mut r)).unwrap(); r.unwrap() };
                            srv_mask_ref = { let mut s = None; device.CreateShaderResourceView(&tex_mask_ref, None, Some(&mut s)).unwrap(); s.unwrap() };
                            vp_ref = D3D11_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: ref_w as f32, Height: ref_h as f32, MinDepth: 0.0, MaxDepth: 1.0 };
                            let _ = SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, width as i32, height as i32, SWP_NOACTIVATE | SWP_HIDEWINDOW);
                            window_shown = false;
                            warmup_frames = 3;
                        }
                        // Rotate 4-texture ring (t0 <- t1 <- t2 <- t3) & 2-slot staging BEFORE writing new F_k into t3
                        // so BOTH Fixed 2X/3X and Adaptive A72/A90/A120 bind the exact (F_{k-3}, F_{k-2}) matching flow!
                        std::mem::swap(&mut t0, &mut t1);
                        std::mem::swap(&mut srv0, &mut srv1);
                        std::mem::swap(&mut t1, &mut t2);
                        std::mem::swap(&mut srv1, &mut srv2);
                        std::mem::swap(&mut t2, &mut t3);
                        std::mem::swap(&mut srv2, &mut srv3);
                        std::mem::swap(&mut stage_read, &mut stage_curr);
                        ctx.CopyResource(&t3, &src_tex);
                    }
                }
                if let Some(ref d) = dup { let _ = d.ReleaseFrame(); }
                has_new_pixels
            } else {
                if hr == Err(DXGI_ERROR_ACCESS_LOST.into()) {
                    eprintln!("[DX11] DXGI_ERROR_ACCESS_LOST -> hiding overlay, dropping dup, re-enumerating output...");
                    let _ = ShowWindow(hwnd, SW_HIDE);
                    window_shown = false;
                    dup = None;
                    std::thread::sleep(Duration::from_millis(250));
                    if let Ok(out) = adapter.EnumOutputs(0) {
                        if let Ok(desc) = out.GetDesc() {
                            let nw = (desc.DesktopCoordinates.right - desc.DesktopCoordinates.left) as u32;
                            let nh = (desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top) as u32;
                            if nw > 0 && nh > 0 && (nw != width || nh != height) {
                                eprintln!("[DX11] Mode switched {}x{} -> {}x{}, resizing before re-dup!", width, height, nw, nh);
                                width = nw; height = nh;
                                t0 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
                                t1 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
                                t2 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
                                t3 = make_tex(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE.0 as u32, D3D11_USAGE_DEFAULT, 0);
                                srv0 = { let mut s = None; device.CreateShaderResourceView(&t0, None, Some(&mut s)).unwrap(); s.unwrap() };
                                srv1 = { let mut s = None; device.CreateShaderResourceView(&t1, None, Some(&mut s)).unwrap(); s.unwrap() };
                                srv2 = { let mut s = None; device.CreateShaderResourceView(&t2, None, Some(&mut s)).unwrap(); s.unwrap() };
                                srv3 = { let mut s = None; device.CreateShaderResourceView(&t3, None, Some(&mut s)).unwrap(); s.unwrap() };
                                ctx.OMSetRenderTargets(None, None);
                                drop(rtv_back);
                                let _ = swap_chain.ResizeBuffers(3, width, height, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SWAP_CHAIN_FLAG(sc_flags as i32));
                                let bb: ID3D11Texture2D = swap_chain.GetBuffer(0).unwrap();
                                let mut new_rtv = None;
                                device.CreateRenderTargetView(&bb, None, Some(&mut new_rtv)).unwrap();
                                rtv_back = new_rtv.unwrap();
                                vp_full = D3D11_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: width as f32, Height: height as f32, MinDepth: 0.0, MaxDepth: 1.0 };
                                ref_w = (width / 2).max(ENC_W as u32);
                                ref_h = (height / 2).max(ENC_H as u32);
                                tex_flow_ref = make_tex(ref_w, ref_h, DXGI_FORMAT_R16G16B16A16_SNORM, (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32, D3D11_USAGE_DEFAULT, 0);
                                rtv_flow_ref = { let mut r = None; device.CreateRenderTargetView(&tex_flow_ref, None, Some(&mut r)).unwrap(); r.unwrap() };
                                srv_flow_ref = { let mut s = None; device.CreateShaderResourceView(&tex_flow_ref, None, Some(&mut s)).unwrap(); s.unwrap() };
                                tex_mask_ref = make_tex(ref_w, ref_h, DXGI_FORMAT_R8_UNORM, (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32, D3D11_USAGE_DEFAULT, 0);
                                rtv_mask_ref = { let mut r = None; device.CreateRenderTargetView(&tex_mask_ref, None, Some(&mut r)).unwrap(); r.unwrap() };
                                srv_mask_ref = { let mut s = None; device.CreateShaderResourceView(&tex_mask_ref, None, Some(&mut s)).unwrap(); s.unwrap() };
                                vp_ref = D3D11_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: ref_w as f32, Height: ref_h as f32, MinDepth: 0.0, MaxDepth: 1.0 };
                                let _ = SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, width as i32, height as i32, SWP_NOACTIVATE | SWP_HIDEWINDOW);
                            }
                        }
                        if let Ok(o1) = out.cast::<IDXGIOutput1>() {
                            if let Ok(new_dup) = o1.DuplicateOutput(&device) {
                                dup = Some(new_dup);
                                warmup_frames = 3;
                                eprintln!("[DX11] Desktop Duplication recovered at {}x{}!", width, height);
                            }
                        }
                    }
                }
                false
            }
        };
        if acquired {
            let now = Instant::now();
            let dt = now.duration_since(last_cap).as_secs_f64().clamp(0.008, 0.100);
            ema_dt_s = ema_dt_s * 0.78 + dt * 0.22;
            last_cap = now;
            real_frames += 1;
            fps_win_real += 1;

            // 1-3. Only run GPU downscale, staging readback, NPU optical flow & flow refinement when FG is ACTIVE!
            // When !active && menu_open, skip all NPU/GPU flow work (0% NPU, near-0% GPU).
            if active {
                // 1. Enqueue async GPU Downscale F_k -> stage_curr
                let t_g0 = Instant::now();
                unsafe {
                    ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    ctx.VSSetShader(&vs, None);
                    ctx.PSSetShader(&ps_down, None);
                    ctx.PSSetSamplers(0, Some(&[Some(sampler.clone())]));
                    ctx.PSSetShaderResources(0, Some(&[Some(srv3.clone())]));
                    ctx.RSSetViewports(Some(&[vp_down]));
                    ctx.OMSetRenderTargets(Some(&[Some(rtv_down.clone())]), None);
                    ctx.Draw(3, 0);
                    ctx.CopyResource(&stage_curr, &tex_down);
                }
                gpu_ms_sum += t_g0.elapsed().as_secs_f64() * 1000.0;

                // 2. NON-BLOCKING check for previous NPU result
                let mut prev_npu = if in_flight {
                    match rx_out.try_recv() {
                        Ok(r) => { in_flight = false; Some(r) }
                        Err(_) => None,
                    }
                } else {
                    None
                };
                if let Some(ref mut r) = prev_npu {
                    std::mem::swap(&mut bgra_pool, &mut r.bgra_recycled);
                }

                // 3. NON-BLOCKING readback of stage_read (only dispatch when NPU worker is idle!)
                if stage_count >= 1 && !in_flight {
                    let mapped_ok = unsafe {
                        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                        let hr = ctx.Map(&stage_read, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32, Some(&mut mapped));
                        if hr.is_ok() {
                            let pitch = mapped.RowPitch as usize;
                            let src_ptr = mapped.pData as *const u8;
                            for y in 0..ENC_H {
                                std::ptr::copy_nonoverlapping(
                                    src_ptr.add(y * pitch),
                                    bgra_pool.as_mut_ptr().add(y * ENC_W * 4),
                                    ENC_W * 4,
                                );
                            }
                            ctx.Unmap(&stage_read, 0);
                            true
                        } else {
                            false
                        }
                    };
                    if mapped_ok {
                        if bgra_pool.len() != ENC_W * ENC_H * 4 { bgra_pool.resize(ENC_W * ENC_H * 4, 0); }
                        if flow_pool.len() != FLOW_H * FLOW_W * 4 { flow_pool.resize(FLOW_H * FLOW_W * 4, 0); }
                        if mask_pool.len() != FLOW_H * FLOW_W { mask_pool.resize(FLOW_H * FLOW_W, 128); }
                        let send_bgra = std::mem::take(&mut bgra_pool);
                        let send_flow = std::mem::take(&mut flow_pool);
                        let send_mask = std::mem::take(&mut mask_pool);
                        if tx_in.send((real_frames, send_bgra, send_flow, send_mask)).is_ok() {
                            in_flight = true;
                        }
                    }
                }

                // Upload fresh NPU flow/mask ONLY if it matches the latest frame (discard late/stale flows -> zero rollback!)
                flow_fresh = false;
                if let Some(res) = prev_npu {
                    let recycle_flow = res.flow_i16;
                    let recycle_mask = res.mask_u8;
                    let is_on_time = res.frame_id + 1 >= real_frames;
                    is_idle_static = res.is_static;
                    if res.ready && is_on_time && !res.is_static {
                        npu_ms_sum += res.npu_ms;
                        npu_runs += 1;
                        last_scene_cut = res.scene_cut;
                        unsafe {
                            let mut m_f = D3D11_MAPPED_SUBRESOURCE::default();
                            ctx.Map(&tex_flow, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut m_f)).unwrap();
                            let f_pitch = m_f.RowPitch as usize;
                            for y in 0..FLOW_H {
                                std::ptr::copy_nonoverlapping(
                                    recycle_flow.as_ptr().add(y * FLOW_W * 4) as *const u8,
                                    (m_f.pData as *mut u8).add(y * f_pitch),
                                    FLOW_W * 8,
                                );
                            }
                            ctx.Unmap(&tex_flow, 0);

                            let mut m_m = D3D11_MAPPED_SUBRESOURCE::default();
                            ctx.Map(&tex_mask, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut m_m)).unwrap();
                            let m_pitch = m_m.RowPitch as usize;
                            for y in 0..FLOW_H {
                                std::ptr::copy_nonoverlapping(
                                    recycle_mask.as_ptr().add(y * FLOW_W),
                                    (m_m.pData as *mut u8).add(y * m_pitch),
                                    FLOW_W,
                                );
                            }
                            ctx.Unmap(&tex_mask, 0);

                            // Pre-refine flow ONCE per real game frame at half screen res (~0.2ms GPU) -> keeps ps_warp ultra-lean (4 fetches)!
                            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                            ctx.VSSetShader(&vs, None);
                            ctx.PSSetShader(&ps_refine, None);
                            ctx.PSSetSamplers(0, Some(&[Some(sampler.clone())]));
                            ctx.PSSetShaderResources(0, Some(&[
                                Some(srv0.clone()), Some(srv1.clone()),
                                Some(srv_flow.clone()), Some(srv_mask.clone()),
                            ]));
                            ctx.RSSetViewports(Some(&[vp_ref]));
                            ctx.OMSetRenderTargets(Some(&[Some(rtv_flow_ref.clone()), Some(rtv_mask_ref.clone())]), None);
                            ctx.Draw(3, 0);
                            ctx.OMSetRenderTargets(None, None);
                        }
                        has_uploaded_flow = true;
                        flow_fresh = true;
                    }
                    flow_pool = recycle_flow;
                    mask_pool = recycle_mask;
                }
            }

            if warmup_frames > 0 {
                warmup_frames -= 1;
            } else if !is_adaptive && (has_uploaded_flow || !active) {
                // Fixed 2X / 3X Mode
                let cur_flags = (if USE_BLOCK1.load(Ordering::Relaxed) { 1 } else { 0 })
                    | (if active { 2 } else { 0 })
                    | (if cas_sharp { 4 } else { 0 })
                    | (if show_graph { 8 } else { 0 })
                    | (if autostart_on { 16 } else { 0 });
                let (n_out, gap_between, min_gap_a) = if mode_idx == 1 {
                    (
                        3usize,
                        Duration::from_secs_f64((ema_dt_s * 0.31).clamp(0.0045, 0.0320)),
                        Duration::from_secs_f64((ema_dt_s * 0.29).clamp(0.0040, 0.0300)),
                    )
                } else {
                    (
                        2usize,
                        Duration::from_secs_f64((ema_dt_s * 0.46).clamp(0.0055, 0.0450)),
                        Duration::from_secs_f64((ema_dt_s * 0.44).clamp(0.0050, 0.0430)),
                    )
                };

                unsafe {
                    let mut present_pass = |mode: i32, alpha: f32, gap: Duration| {
                        wait_until(last_present + gap);
                        let now_p = Instant::now();
                        let ft_ms = (now_p.duration_since(last_present).as_secs_f64() * 1000.0).clamp(0.5, 40.0) as f32;
                        graph_ring.copy_within(1..64, 0);
                        graph_ring[63] = ft_ms;

                        ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                        ctx.VSSetShader(&vs, None);
                        ctx.PSSetSamplers(0, Some(&[Some(sampler.clone())]));
                        ctx.OMSetRenderTargets(Some(&[Some(rtv_back.clone())]), None);
                        ctx.RSSetViewports(Some(&[vp_full]));
                        ctx.PSSetShader(if mode == 1 { &ps_copy } else { &ps_warp }, None);
                        ctx.PSSetConstantBuffers(0, Some(&[Some(cb.clone())]));
                        ctx.PSSetShaderResources(0, Some(&[
                            Some(srv0.clone()), Some(srv1.clone()),
                            Some(srv_flow_ref.clone()), Some(srv_mask_ref.clone()),
                        ]));
                        let mut m_cb = D3D11_MAPPED_SUBRESOURCE::default();
                        ctx.Map(&cb, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut m_cb)).unwrap();
                        *(m_cb.pData as *mut ParamsCB) = ParamsCB {
                            res: [width as f32, height as f32],
                            mode,
                            show_fps,
                            real_fps: disp_real_fps,
                            out_fps: disp_out_fps,
                            alpha,
                            mode_idx,
                            split_mode: if split_mode { 1 } else { 0 },
                            menu_open: if menu_open { 1 } else { 0 },
                            menu_sel,
                            flags: cur_flags,
                            graph: graph_ring,
                        };
                        ctx.Unmap(&cb, 0);
                        ctx.Draw(3, 0);
                        let _ = swap_chain.Present(0, present_flags);
                        last_present = Instant::now();
                        if !window_shown {
                            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                            let _ = SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, width as i32, height as i32, SWP_NOACTIVATE | SWP_SHOWWINDOW);
                            window_shown = true;
                        }
                        out_frames += 1;
                        fps_win_out += 1;
                    };

                    if !active {
                        present_pass(1, 1.0, min_gap_a);
                    } else {
                        for k in 1..n_out {
                            let alpha = (k as f32) / (n_out as f32);
                            let pmode = if last_scene_cut || is_idle_static || !flow_fresh { 1 } else { 0 };
                            let g = if k == 1 { min_gap_a } else { gap_between };
                            present_pass(pmode, alpha, g);
                        }
                        present_pass(1, 1.0, gap_between);
                    }
                }
            }

            stage_count = stage_count.saturating_add(1);
            pair_start = Instant::now();
        }

        // TRUE Fractional-Clock Adaptive Mode (A72 / A90 / A120): decoupled clock with max 4x multiplier cap (prevents GPU starvation on heavy 20 FPS games!)
        if is_adaptive && warmup_frames == 0 && (has_uploaded_flow || !active) {
            let base_fps = (1.0 / ema_dt_s).clamp(12.0, 120.0);
            let want_fps: f64 = match mode_idx { 2 => 72.0, 3 => 90.0, _ => 120.0 };
            let target_fps = want_fps.min((base_fps * 4.0).max(48.0));
            let target_dt = Duration::from_secs_f64(1.0 / target_fps);
            let now = Instant::now();
            if now >= next_adaptive_tick {
                let ft_ms = (now.duration_since(last_present).as_secs_f64() * 1000.0).clamp(0.5, 40.0) as f32;
                graph_ring.copy_within(1..64, 0);
                graph_ring[63] = ft_ms;

                // Exact fractional phase [0.0 .. 1.0] between t0 and t1!
                let alpha = (now.duration_since(pair_start).as_secs_f64() / ema_dt_s).clamp(0.0, 1.0) as f32;
                let mode = if !active || is_idle_static || last_scene_cut || !flow_fresh || alpha >= 0.96 { 1 } else { 0 };
                let cur_flags = (if USE_BLOCK1.load(Ordering::Relaxed) { 1 } else { 0 })
                    | (if active { 2 } else { 0 })
                    | (if cas_sharp { 4 } else { 0 })
                    | (if show_graph { 8 } else { 0 })
                    | (if autostart_on { 16 } else { 0 });

                unsafe {
                    ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    ctx.VSSetShader(&vs, None);
                    ctx.PSSetSamplers(0, Some(&[Some(sampler.clone())]));
                    ctx.OMSetRenderTargets(Some(&[Some(rtv_back.clone())]), None);
                    ctx.RSSetViewports(Some(&[vp_full]));
                    ctx.PSSetShader(if mode == 1 { &ps_copy } else { &ps_warp }, None);
                    ctx.PSSetConstantBuffers(0, Some(&[Some(cb.clone())]));
                    ctx.PSSetShaderResources(0, Some(&[
                        Some(srv0.clone()), Some(srv1.clone()),
                        Some(srv_flow_ref.clone()), Some(srv_mask_ref.clone()),
                    ]));
                    let mut m_cb = D3D11_MAPPED_SUBRESOURCE::default();
                    ctx.Map(&cb, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut m_cb)).unwrap();
                    *(m_cb.pData as *mut ParamsCB) = ParamsCB {
                        res: [width as f32, height as f32],
                        mode,
                        show_fps,
                        real_fps: disp_real_fps,
                        out_fps: disp_out_fps,
                        alpha,
                        mode_idx,
                        split_mode: if split_mode { 1 } else { 0 },
                        menu_open: if menu_open { 1 } else { 0 },
                        menu_sel,
                        flags: cur_flags,
                        graph: graph_ring,
                    };
                    ctx.Unmap(&cb, 0);
                    ctx.Draw(3, 0);
                    let _ = swap_chain.Present(0, present_flags);
                    if !window_shown {
                        let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                        let _ = SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, width as i32, height as i32, SWP_NOACTIVATE | SWP_SHOWWINDOW);
                        window_shown = true;
                    }
                }
                last_present = Instant::now();
                out_frames += 1;
                fps_win_out += 1;

                next_adaptive_tick += target_dt;
                if now.saturating_duration_since(next_adaptive_tick) > target_dt * 2 {
                    next_adaptive_tick = now + target_dt;
                }
            } else {
                let rem = next_adaptive_tick.saturating_duration_since(now);
                if rem > Duration::from_micros(600) {
                    sleep_hr(rem - Duration::from_micros(300));
                } else {
                    std::hint::spin_loop();
                }
            }
        } else if !acquired {
            continue;
        }
    }

    drop(tx_in);
    let _ = npu_thread.join();

    let total_s = t_start.elapsed().as_secs_f64();
    let avg_npu = if npu_runs > 0 { npu_ms_sum / npu_runs as f64 } else { 0.0 };
    let avg_gpu = if npu_runs > 0 { gpu_ms_sum / npu_runs as f64 } else { 0.0 };
    let json = format!(
        "{{\"ok\":true,\"duration_s\":{:.2},\"resolution\":[{},{}],\"real_captured_fps\":{:.1},\"output_displayed_fps\":{:.1},\"avg_npu_ms\":{:.2},\"avg_gpu_ms\":{:.2}}}",
        total_s, width, height, real_frames as f64 / total_s, out_frames as f64 / total_s, avg_npu, avg_gpu
    );
    println!("RUST_NPU_STATS: {json}");
    if !stats_out.is_empty() {
        let _ = std::fs::write(&stats_out, &json);
    }

    unsafe {
        remove_tray_icon(hwnd);
        if let Some(h) = ll_hook {
            let _ = UnhookWindowsHookEx(h);
        }
        let _ = DestroyWindow(hwnd);
        timeEndPeriod(1);
    }
}
