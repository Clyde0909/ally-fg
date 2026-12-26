use libloading::{Library, Symbol};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "system" fn(version: u32) -> *const *const c_void,
    get_version_string: unsafe extern "system" fn() -> *const c_char,
}

type OrtStatusPtr = *mut c_void;
type OrtEnvPtr = *mut c_void;
type OrtSessionOptionsPtr = *mut c_void;
type OrtSessionPtr = *mut c_void;
type OrtMemoryInfoPtr = *mut c_void;
type OrtValuePtr = *mut c_void;
type OrtTensorTypeAndShapeInfoPtr = *mut c_void;
type OrtEpDevicePtr = *const c_void;

// Exact 0-based vtable indices verified from official onnxruntime_c_api.h (ORT 1.25)
const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_IS_TENSOR: usize = 50;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_TENSOR_ELEMENT_TYPE: usize = 60;
const IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT: usize = 64;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_RELEASE_ENV: usize = 92;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_MEMORY_INFO: usize = 94;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;
const IDX_REGISTER_EP_LIBRARY: usize = 301;
const IDX_GET_EP_DEVICES: usize = 303;
const IDX_APPEND_EP_V2: usize = 304;
const IDX_EP_DEVICE_NAME: usize = 312;

const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: i32 = 1;

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

pub const ENC_W: usize = 384;
pub const ENC_H: usize = 224;
pub const FLOW_W: usize = ENC_W / 2; // 192 (native block0 output, 4x less VRAM/CPU!)
pub const FLOW_H: usize = ENC_H / 2; // 112
const B0_LOW_W: usize = FLOW_W / 2;  // 96
const B0_LOW_H: usize = FLOW_H / 2;  // 56

pub struct NpuFlowEngine {
    _lib: Library,
    api: *const *const c_void,
    env: OrtEnvPtr,
    mem_info: OrtMemoryInfoPtr,
    sess_enc: OrtSessionPtr,
    sess_b0: OrtSessionPtr,
    sess_b1: OrtSessionPtr,

    // Reusable buffers (zero per-frame heap allocations!)
    x_prev: Vec<f32>,      // [1, 3, 224, 384]
    x_curr: Vec<f32>,      // [1, 3, 224, 384]
    f_prev: Vec<f32>,      // [1, 4, 224, 384]
    f_curr: Vec<f32>,      // [1, 4, 224, 384]
    b0_in: Vec<f32>,       // [1, 15, 112, 192]
    b0_raw: Vec<f32>,      // [1, 52, 56, 96]
    b0_d2s: Vec<f32>,      // [13, 112, 192]
    b1_in: Vec<f32>,       // [1, 28, 224, 384]
    b1_raw: Vec<f32>,      // [1, 52, 112, 192]
    pub flow_uv: Vec<f32>, // [112 * 192 * 4] RGBA32F
    pub mask: Vec<f32>,    // [112 * 192] R32F
    pub last_scene_cut: bool,
    pub last_is_static: bool,
    pub last_pair_a: u64,
    pub last_pair_b: u64,
    pub has_b1: bool,
    primed: bool,
    prev_gen: u64,
    prev_frame_id: u64,
    enc_in_name: CString,
    enc_out_name: CString,
    b0_in_name: CString,
    b0_out_name: CString,
    b1_in_name: CString,
    b1_out_name: CString,
}

impl NpuFlowEngine {
    unsafe fn check_api(api: *const *const c_void, status: OrtStatusPtr, ctx: &str) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        let get_msg: unsafe extern "system" fn(OrtStatusPtr) -> *const c_char =
            std::mem::transmute(*api.add(IDX_GET_ERROR_MESSAGE));
        let rel_status: unsafe extern "system" fn(OrtStatusPtr) =
            std::mem::transmute(*api.add(IDX_RELEASE_STATUS));
        let msg = CStr::from_ptr(get_msg(status)).to_string_lossy().into_owned();
        rel_status(status);
        Err(format!("{ctx}: {msg}"))
    }

    pub fn new(
        ort_dll: &str,
        vitis_dll: &str,
        enc_model: &str,
        b0_model: &str,
        b1_model: Option<&str>,
        cache_root: &str,
    ) -> Result<Self, String> {
        unsafe {
            let lib = Library::new(ort_dll).map_err(|e| format!("LoadLibrary({ort_dll}): {e}"))?;
            let get_base: Symbol<unsafe extern "system" fn() -> *const OrtApiBase> =
                lib.get(b"OrtGetApiBase\0").map_err(|e| format!("OrtGetApiBase: {e}"))?;
            let base = &*get_base();
            let ver = CStr::from_ptr((base.get_version_string)()).to_string_lossy();
            eprintln!("[NPU] Loaded ONNX Runtime {ver}");

            let api = (base.get_api)(22);
            if api.is_null() {
                return Err("OrtGetApiBase()->GetApi(22) returned null".into());
            }

            let is_v426 = std::path::Path::new(enc_model)
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.contains("rife426"))
                .unwrap_or(false);
            let mut engine = Self {
                _lib: lib,
                api,
                env: ptr::null_mut(),
                mem_info: ptr::null_mut(),
                sess_enc: ptr::null_mut(),
                sess_b0: ptr::null_mut(),
                sess_b1: ptr::null_mut(),
                x_prev: vec![0.0; 3 * ENC_H * ENC_W],
                x_curr: vec![0.0; 3 * ENC_H * ENC_W],
                f_prev: vec![0.0; 4 * ENC_H * ENC_W],
                f_curr: vec![0.0; 4 * ENC_H * ENC_W],
                b0_in: vec![0.0; 15 * FLOW_H * FLOW_W],
                b0_raw: vec![0.0; 52 * B0_LOW_H * B0_LOW_W],
                b0_d2s: vec![0.0; 13 * FLOW_H * FLOW_W],
                b1_in: vec![0.0; 28 * ENC_H * ENC_W],
                b1_raw: vec![0.0; 52 * FLOW_H * FLOW_W],
                flow_uv: vec![0.0; FLOW_H * FLOW_W * 4],
                mask: vec![0.5; FLOW_H * FLOW_W],
                last_scene_cut: false,
                last_is_static: false,
                last_pair_a: 0,
                last_pair_b: 0,
                has_b1: false,
                primed: false,
                prev_gen: 0,
                prev_frame_id: 0,
                enc_in_name: CString::new(if is_v426 { "/ifnet/Slice_3_output_0" } else { "/Reshape_11_output_0" }).unwrap(),
                enc_out_name: CString::new(if is_v426 { "/ifnet/encode/cnn3/ConvTranspose_output_0" } else { "/encode/cnn3/ConvTranspose_output_0" }).unwrap(),
                b0_in_name: CString::new(if is_v426 { "/ifnet/block0/Resize_output_0" } else { "/block0/Resize_output_0" }).unwrap(),
                b0_out_name: CString::new(if is_v426 { "/ifnet/block0/lastconv/lastconv.0/ConvTranspose_output_0" } else { "/block0/lastconv/lastconv.0/ConvTranspose_output_0" }).unwrap(),
                b1_in_name: CString::new("/block1/Resize_output_0").unwrap(),
                b1_out_name: CString::new("/block1/lastconv/lastconv.0/ConvTranspose_output_0").unwrap(),
            };

            let b0_ch_sz = FLOW_H * FLOW_W;
            for v in &mut engine.b0_in[14 * b0_ch_sz..15 * b0_ch_sz] {
                *v = 0.5;
            }
            let enc_ch_sz = ENC_H * ENC_W;
            for v in &mut engine.b1_in[14 * enc_ch_sz..15 * enc_ch_sz] {
                *v = 0.5;
            }

            // 1. CreateEnv (WARNING level = 2)
            let create_env: unsafe extern "system" fn(i32, *const c_char, *mut OrtEnvPtr) -> OrtStatusPtr =
                std::mem::transmute(*api.add(IDX_CREATE_ENV));
            let log_id = CString::new("ally_fg").unwrap();
            let st = create_env(2, log_id.as_ptr(), &mut engine.env);
            Self::check_api(api, st, "CreateEnv")?;

            // 2. Register VitisAIExecutionProvider DLL directly
            let reg_ep: unsafe extern "system" fn(OrtEnvPtr, *const c_char, *const u16) -> OrtStatusPtr =
                std::mem::transmute(*api.add(IDX_REGISTER_EP_LIBRARY));
            let ep_reg_name = CString::new("VitisAIExecutionProvider").unwrap();
            let vitis_w = to_wide(vitis_dll);
            let st = reg_ep(engine.env, ep_reg_name.as_ptr(), vitis_w.as_ptr());
            Self::check_api(api, st, "RegisterExecutionProviderLibrary(VitisAI)")?;

            // 3. Find VitisAIExecutionProvider OrtEpDevice
            let get_devs: unsafe extern "system" fn(OrtEnvPtr, *mut *const OrtEpDevicePtr, *mut usize) -> OrtStatusPtr =
                std::mem::transmute(*api.add(IDX_GET_EP_DEVICES));
            let dev_name_fn: unsafe extern "system" fn(OrtEpDevicePtr) -> *const c_char =
                std::mem::transmute(*api.add(IDX_EP_DEVICE_NAME));

            let mut devs_ptr: *const OrtEpDevicePtr = ptr::null();
            let mut num_devs: usize = 0;
            let st = get_devs(engine.env, &mut devs_ptr, &mut num_devs);
            Self::check_api(api, st, "GetEpDevices")?;
            if num_devs == 0 || devs_ptr.is_null() {
                return Err(
                    "No ONNX Runtime EP devices returned by GetEpDevices. Please verify your AMD XDNA 2 NPU driver and Microsoft.WinML.AMD.NPU.EP.Framework installation."
                        .into(),
                );
            }
            let devs_slice = std::slice::from_raw_parts(devs_ptr, num_devs);
            let mut npu_dev: OrtEpDevicePtr = ptr::null();
            for &d in devs_slice {
                if d.is_null() { continue; }
                let nm_ptr = dev_name_fn(d);
                if nm_ptr.is_null() { continue; }
                let nm = CStr::from_ptr(nm_ptr).to_string_lossy();
                if nm == "VitisAIExecutionProvider" {
                    npu_dev = d;
                    break;
                }
            }
            if npu_dev.is_null() {
                return Err(
                    "VitisAIExecutionProvider device not found. Please verify AMD XDNA 2 NPU hardware, NPU driver, and Windows ML AMD NPU EP."
                        .into(),
                );
            }
            eprintln!("[NPU] Found AMD XDNA 2 NPU (VitisAIExecutionProvider)!");

            // 4. CreateCpuMemoryInfo
            let create_mem: unsafe extern "system" fn(i32, i32, *mut OrtMemoryInfoPtr) -> OrtStatusPtr =
                std::mem::transmute(*api.add(IDX_CREATE_CPU_MEMORY_INFO));
            let st = create_mem(1, 0, &mut engine.mem_info);
            Self::check_api(api, st, "CreateCpuMemoryInfo")?;

            // Helper to create an NPU session
            let env_ptr = engine.env;
            let create_npu_session = |model_path: &str, cache_sub: &str, cache_key: &str| -> Result<OrtSessionPtr, String> {
                let create_so: unsafe extern "system" fn(*mut OrtSessionOptionsPtr) -> OrtStatusPtr =
                    std::mem::transmute(*api.add(IDX_CREATE_SESSION_OPTIONS));
                let append_v2: unsafe extern "system" fn(
                    OrtSessionOptionsPtr, OrtEnvPtr, *const OrtEpDevicePtr, usize,
                    *const *const c_char, *const *const c_char, usize
                ) -> OrtStatusPtr = std::mem::transmute(*api.add(IDX_APPEND_EP_V2));
                let create_sess: unsafe extern "system" fn(OrtEnvPtr, *const u16, OrtSessionOptionsPtr, *mut OrtSessionPtr) -> OrtStatusPtr =
                    std::mem::transmute(*api.add(IDX_CREATE_SESSION));
                let rel_so: unsafe extern "system" fn(OrtSessionOptionsPtr) =
                    std::mem::transmute(*api.add(IDX_RELEASE_SESSION_OPTIONS));

                let mut so: OrtSessionOptionsPtr = ptr::null_mut();
                Self::check_api(api, create_so(&mut so), "CreateSessionOptions")?;

                let dev_arr = [npu_dev];
                // Pre-compiled EP Context models embed their own cache key; pass 0 provider options!
                let r = if model_path.ends_with("_ctx.onnx") {
                    append_v2(so, env_ptr, dev_arr.as_ptr(), 1, ptr::null(), ptr::null(), 0)
                } else {
                    let k1 = CString::new("cache_dir").unwrap();
                    let k2 = CString::new("cache_key").unwrap();
                    let v1 = CString::new(format!("{cache_root}\\{cache_sub}")).unwrap();
                    let v2 = CString::new(cache_key).unwrap();
                    let keys = [k1.as_ptr(), k2.as_ptr()];
                    let vals = [v1.as_ptr(), v2.as_ptr()];
                    append_v2(so, env_ptr, dev_arr.as_ptr(), 1, keys.as_ptr(), vals.as_ptr(), 2)
                };
                if !r.is_null() {
                    rel_so(so);
                    Self::check_api(api, r, "AppendEP_V2")?;
                }

                let mut sess: OrtSessionPtr = ptr::null_mut();
                let mp = to_wide(model_path);
                let r2 = create_sess(env_ptr, mp.as_ptr(), so, &mut sess);
                rel_so(so);
                Self::check_api(api, r2, &format!("CreateSession({model_path})"))?;
                Ok(sess)
            };

            engine.sess_enc = create_npu_session(enc_model, "vaip_enc_384", "enc_384_v1")?;
            engine.sess_b0 = create_npu_session(b0_model, "vaip_b0_384", "b0_384_v1")?;
            if let Some(b1_p) = b1_model {
                if std::path::Path::new(b1_p).exists() {
                    if let Ok(s1) = create_npu_session(b1_p, "vaip_b1_384", "b1_384_v1") {
                        engine.sess_b1 = s1;
                        engine.has_b1 = true;
                    }
                }
            }
            let ver_tag = if is_v426 { "RIFE v4.26" } else { "RIFE v4.25" };
            eprintln!("[NPU] {ver_tag} 384x224 XDNA 2 NPU sessions ready (encode + block0, has_b1={})!", engine.has_b1);
            Ok(engine)
        }
    }

    /// Convert ENC_W x ENC_H BGRA8 bytes to planar [1, 3, ENC_H, ENC_W] RGB f32 [0..1]
    /// Auto-vectorized with chunks_exact + zipped row slices (zero bounds checks in inner loop).
    fn bgra_to_planar_rgb(bgra: &[u8], row_pitch: usize, dst: &mut [f32]) {
        let plane = ENC_H * ENC_W;
        let (r_plane, rest) = dst.split_at_mut(plane);
        let (g_plane, b_plane) = rest.split_at_mut(plane);
        const INV255: f32 = 1.0 / 255.0;
        for y in 0..ENC_H {
            let src_row = &bgra[y * row_pitch..y * row_pitch + ENC_W * 4];
            let dst_off = y * ENC_W;
            let r_row = &mut r_plane[dst_off..dst_off + ENC_W];
            let g_row = &mut g_plane[dst_off..dst_off + ENC_W];
            let b_row = &mut b_plane[dst_off..dst_off + ENC_W];
            for (((px, r), g), b) in src_row
                .chunks_exact(4)
                .zip(r_row.iter_mut())
                .zip(g_row.iter_mut())
                .zip(b_row.iter_mut())
            {
                *b = px[0] as f32 * INV255;
                *g = px[1] as f32 * INV255;
                *r = px[2] as f32 * INV255;
            }
        }
    }

    fn validate_tensor_meta(
        is_tensor: i32,
        elem_type: i32,
        elem_count: usize,
        expected_len: usize,
        ptr_non_null: bool,
        out_name: &str,
    ) -> Result<(), String> {
        if is_tensor == 0 {
            return Err(format!("Model output '{out_name}' is not a tensor"));
        }
        if elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT {
            return Err(format!(
                "Model output '{out_name}' has incompatible element type {elem_type} (expected float32={ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT})"
            ));
        }
        if elem_count != expected_len {
            return Err(format!(
                "Model output '{out_name}' element count mismatch: got {elem_count}, expected {expected_len}"
            ));
        }
        if !ptr_non_null {
            return Err(format!("Model output '{out_name}' returned null data pointer"));
        }
        Ok(())
    }

    unsafe fn run_single_raw(api: *const *const c_void, mem_info: OrtMemoryInfoPtr, sess: OrtSessionPtr, in_name: &CStr, out_name: &CStr, data: &mut [f32], shape: &[i64], out_dst: &mut [f32]) -> Result<(), String> {
        let create_tensor: unsafe extern "system" fn(
            OrtMemoryInfoPtr, *mut c_void, usize, *const i64, usize, i32, *mut OrtValuePtr
        ) -> OrtStatusPtr = std::mem::transmute(*api.add(IDX_CREATE_TENSOR_WITH_DATA));
        let run_fn: unsafe extern "system" fn(
            OrtSessionPtr, *const c_void, *const *const c_char, *const OrtValuePtr, usize,
            *const *const c_char, usize, *mut OrtValuePtr
        ) -> OrtStatusPtr = std::mem::transmute(*api.add(IDX_RUN));
        let is_tensor_fn: unsafe extern "system" fn(OrtValuePtr, *mut i32) -> OrtStatusPtr =
            std::mem::transmute(*api.add(IDX_IS_TENSOR));
        let get_type_shape: unsafe extern "system" fn(OrtValuePtr, *mut OrtTensorTypeAndShapeInfoPtr) -> OrtStatusPtr =
            std::mem::transmute(*api.add(IDX_GET_TENSOR_TYPE_AND_SHAPE));
        let get_elem_type: unsafe extern "system" fn(OrtTensorTypeAndShapeInfoPtr, *mut i32) -> OrtStatusPtr =
            std::mem::transmute(*api.add(IDX_GET_TENSOR_ELEMENT_TYPE));
        let get_elem_count: unsafe extern "system" fn(OrtTensorTypeAndShapeInfoPtr, *mut usize) -> OrtStatusPtr =
            std::mem::transmute(*api.add(IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT));
        let rel_info: unsafe extern "system" fn(OrtTensorTypeAndShapeInfoPtr) =
            std::mem::transmute(*api.add(IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO));
        let get_data: unsafe extern "system" fn(OrtValuePtr, *mut *mut c_void) -> OrtStatusPtr =
            std::mem::transmute(*api.add(IDX_GET_TENSOR_MUTABLE_DATA));
        let rel_val: unsafe extern "system" fn(OrtValuePtr) =
            std::mem::transmute(*api.add(IDX_RELEASE_VALUE));

        let mut in_val: OrtValuePtr = ptr::null_mut();
        Self::check_api(
            api,
            create_tensor(
                mem_info,
                data.as_mut_ptr() as *mut c_void,
                data.len() * std::mem::size_of::<f32>(),
                shape.as_ptr(),
                shape.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &mut in_val,
            ),
            "CreateTensor",
        )?;

        let in_names = [in_name.as_ptr()];
        let out_names = [out_name.as_ptr()];
        let in_vals = [in_val];
        let mut out_val: OrtValuePtr = ptr::null_mut();
        let st = run_fn(sess, ptr::null(), in_names.as_ptr(), in_vals.as_ptr(), 1, out_names.as_ptr(), 1, &mut out_val);
        rel_val(in_val);
        Self::check_api(api, st, "Session::Run")?;
        if out_val.is_null() {
            return Err("Session::Run returned null output OrtValue".into());
        }

        // Validate output tensor type, element count, and pointer BEFORE reading (prevents UB on incompatible models!)
        let out_label = out_name.to_string_lossy();
        let res = (|| -> Result<(), String> {
            let mut is_t: i32 = 0;
            Self::check_api(api, is_tensor_fn(out_val, &mut is_t), "IsTensor")?;
            let mut info: OrtTensorTypeAndShapeInfoPtr = ptr::null_mut();
            Self::check_api(api, get_type_shape(out_val, &mut info), "GetTensorTypeAndShape")?;
            let mut elem_type: i32 = 0;
            let mut elem_count: usize = 0;
            let meta_res = (|| -> Result<(), String> {
                Self::check_api(api, get_elem_type(info, &mut elem_type), "GetTensorElementType")?;
                Self::check_api(api, get_elem_count(info, &mut elem_count), "GetTensorShapeElementCount")?;
                Ok(())
            })();
            if !info.is_null() {
                rel_info(info);
            }
            meta_res?;

            let mut raw_ptr: *mut c_void = ptr::null_mut();
            Self::check_api(api, get_data(out_val, &mut raw_ptr), "GetTensorMutableData")?;
            Self::validate_tensor_meta(is_t, elem_type, elem_count, out_dst.len(), !raw_ptr.is_null(), &out_label)?;
            let slice = std::slice::from_raw_parts(raw_ptr as *const f32, out_dst.len());
            out_dst.copy_from_slice(slice);
            Ok(())
        })();

        rel_val(out_val);
        res
    }

    pub fn process_frame(&mut self, gen: u64, frame_id: u64, bgra: &[u8], row_pitch: usize, use_b1: bool) -> Result<bool, String> {
        if gen != self.prev_gen {
            self.primed = false;
            self.prev_gen = gen;
            self.prev_frame_id = 0;
        } else if self.primed && frame_id <= self.prev_frame_id {
            // Reject non-monotonic input within same generation without touching history!
            return Ok(false);
        }
        Self::bgra_to_planar_rgb(bgra, row_pitch, &mut self.x_curr);

        // Fast strided Scene-Cut & Static/Duplicate Detection (~0.02ms CPU):
        // - mean_diff > 0.22: cutscene / menu cut -> skip warp
        // - mean_diff < 0.0008: static/duplicate frame -> skip NPU (do NOT overwrite prev_frame_id!)
        if self.primed {
            let mut sad = 0.0f32;
            let mut cnt = 0u32;
            let step = 17;
            let mut idx = 0;
            let len = self.x_curr.len();
            while idx < len {
                sad += (self.x_curr[idx] - self.x_prev[idx]).abs();
                cnt += 1;
                idx += step;
            }
            let mean_diff = sad / (cnt.max(1) as f32);
            self.last_scene_cut = mean_diff > 0.22;
            self.last_is_static = mean_diff < 0.0008;
            if self.last_is_static {
                self.last_pair_a = self.prev_frame_id;
                self.last_pair_b = frame_id;
                return Ok(true); // Auto-Idle: skip both NPU passes when screen is truly static!
            }
        } else {
            self.last_scene_cut = false;
            self.last_is_static = false;
        }

        // 1. Run rife_encode on XDNA 2 NPU
        unsafe {
            Self::run_single_raw(
                self.api, self.mem_info, self.sess_enc,
                &self.enc_in_name, &self.enc_out_name,
                &mut self.x_curr, &[1, 3, ENC_H as i64, ENC_W as i64], &mut self.f_curr,
            )?;
        }

        if !self.primed {
            std::mem::swap(&mut self.x_prev, &mut self.x_curr);
            std::mem::swap(&mut self.f_prev, &mut self.f_curr);
            self.prev_frame_id = frame_id;
            self.primed = true;
            return Ok(false);
        }

        // 2. Anti-aliased 2x2 box-average downscale into b0_in [1, 15, 112, 192]
        // Auto-vectorized with chunks_exact(2) row pairs (zero bounds checks).
        let b0_ch_sz = FLOW_H * FLOW_W;
        let pack_down2_box = |src: &[f32], n_ch: usize, dst: &mut [f32], dst_ch_start: usize| {
            for c in 0..n_ch {
                let s_base = c * ENC_H * ENC_W;
                let d_base = (dst_ch_start + c) * b0_ch_sz;
                for y in 0..FLOW_H {
                    let sr0 = s_base + (y * 2) * ENC_W;
                    let sr1 = sr0 + ENC_W;
                    let dr = d_base + y * FLOW_W;
                    let row0 = &src[sr0..sr0 + ENC_W];
                    let row1 = &src[sr1..sr1 + ENC_W];
                    let dst_row = &mut dst[dr..dr + FLOW_W];
                    for ((p0, p1), out) in row0
                        .chunks_exact(2)
                        .zip(row1.chunks_exact(2))
                        .zip(dst_row.iter_mut())
                    {
                        *out = 0.25 * (p0[0] + p0[1] + p1[0] + p1[1]);
                    }
                }
            }
        };
        pack_down2_box(&self.x_prev, 3, &mut self.b0_in, 0);
        pack_down2_box(&self.x_curr, 3, &mut self.b0_in, 3);
        pack_down2_box(&self.f_prev, 4, &mut self.b0_in, 6);
        pack_down2_box(&self.f_curr, 4, &mut self.b0_in, 10);

        // 3. Run rife_block0 on XDNA 2 NPU -> [1, 52, 56, 96]
        unsafe {
            Self::run_single_raw(
                self.api, self.mem_info, self.sess_b0,
                &self.b0_in_name, &self.b0_out_name,
                &mut self.b0_in, &[1, 15, FLOW_H as i64, FLOW_W as i64], &mut self.b0_raw,
            )?;
        }

        // 4. Fused DepthToSpace(2) (CRD)
        let hw_low = B0_LOW_H * B0_LOW_W;
        let hw_mid = FLOW_H * FLOW_W;
        let inv_w: f32 = 1.0 / (FLOW_W as f32);
        let inv_h: f32 = 1.0 / (FLOW_H as f32);

        if use_b1 && self.has_b1 {
            // Unpack all 13 channels [flow(4), mask(1), feat(8)] into b0_d2s [13, 112, 192]
            for c in 0..13 {
                let d_base = c * hw_mid;
                for y in 0..B0_LOW_H {
                    for x in 0..B0_LOW_W {
                        let src_idx = y * B0_LOW_W + x;
                        for sy in 0..2 {
                            let oy = y * 2 + sy;
                            for sx in 0..2 {
                                let ox = x * 2 + sx;
                                let sub = sy * 2 + sx;
                                self.b0_d2s[d_base + oy * FLOW_W + ox] = self.b0_raw[(c * 4 + sub) * hw_low + src_idx];
                            }
                        }
                    }
                }
            }

            // Upscale b0_d2s 2x to 384x224 into b1_in[14, 16..28] & bilinear-warp x_prev/x_curr/f_prev/f_curr
            let hw_hi = ENC_H * ENC_W;
            let sample_up2 = |plane: &[f32], x: usize, y: usize| -> f32 {
                let fx = (x as f32 + 0.5) * 0.5 - 0.5;
                let fy = (y as f32 + 0.5) * 0.5 - 0.5;
                let x0 = (fx.floor() as isize).clamp(0, (FLOW_W - 1) as isize) as usize;
                let y0 = (fy.floor() as isize).clamp(0, (FLOW_H - 1) as isize) as usize;
                let x1 = (x0 + 1).min(FLOW_W - 1);
                let y1 = (y0 + 1).min(FLOW_H - 1);
                let wx = (fx - x0 as f32).clamp(0.0, 1.0);
                let wy = (fy - y0 as f32).clamp(0.0, 1.0);
                let r0 = y0 * FLOW_W;
                let r1 = y1 * FLOW_W;
                let a = plane[r0 + x0] * (1.0 - wx) + plane[r0 + x1] * wx;
                let b = plane[r1 + x0] * (1.0 - wx) + plane[r1 + x1] * wx;
                a * (1.0 - wy) + b * wy
            };

            let b0_f0x = &self.b0_d2s[0 * hw_mid..1 * hw_mid];
            let b0_f0y = &self.b0_d2s[1 * hw_mid..2 * hw_mid];
            let b0_f1x = &self.b0_d2s[2 * hw_mid..3 * hw_mid];
            let b0_f1y = &self.b0_d2s[3 * hw_mid..4 * hw_mid];
            let b0_msk = &self.b0_d2s[4 * hw_mid..5 * hw_mid];

            for y in 0..ENC_H {
                let row_off = y * ENC_W;
                for x in 0..ENC_W {
                    let p = row_off + x;
                    let f0x = sample_up2(b0_f0x, x, y) * 2.0;
                    let f0y = sample_up2(b0_f0y, x, y) * 2.0;
                    let f1x = sample_up2(b0_f1x, x, y) * 2.0;
                    let f1y = sample_up2(b0_f1y, x, y) * 2.0;

                    // Exact RIFE block1 channel layout [28 ch]:
                    // 0..3=wx0, 3..7=wf0, 7..10=wx1, 10..14=wf1, 14=t(0.5), 15=mask, 16..24=feat(8), 24..28=flow(4)
                    self.b1_in[15 * hw_hi + p] = sample_up2(b0_msk, x, y);
                    self.b1_in[24 * hw_hi + p] = f0x;
                    self.b1_in[25 * hw_hi + p] = f0y;
                    self.b1_in[26 * hw_hi + p] = f1x;
                    self.b1_in[27 * hw_hi + p] = f1y;

                    // Bilinear warp coordinates for frame 0 -> [0..3]=wx0, [3..7]=wf0
                    let gx0 = (x as f32 + f0x).clamp(0.0, (ENC_W - 1) as f32 - 1e-4);
                    let gy0 = (y as f32 + f0y).clamp(0.0, (ENC_H - 1) as f32 - 1e-4);
                    let ix0 = gx0 as usize; let iy0 = gy0 as usize;
                    let wx0 = gx0 - ix0 as f32; let wy0 = gy0 - iy0 as f32;
                    let w00 = (1.0 - wx0) * (1.0 - wy0); let w01 = wx0 * (1.0 - wy0);
                    let w10 = (1.0 - wx0) * wy0; let w11 = wx0 * wy0;
                    let i00 = iy0 * ENC_W + ix0; let i10 = i00 + ENC_W;
                    for c in 0..3 {
                        let base = c * hw_hi;
                        self.b1_in[base + p] = self.x_prev[base + i00] * w00 + self.x_prev[base + i00 + 1] * w01
                                             + self.x_prev[base + i10] * w10 + self.x_prev[base + i10 + 1] * w11;
                    }
                    for c in 0..4 {
                        let base = c * hw_hi;
                        self.b1_in[(3 + c) * hw_hi + p] = self.f_prev[base + i00] * w00 + self.f_prev[base + i00 + 1] * w01
                                                        + self.f_prev[base + i10] * w10 + self.f_prev[base + i10 + 1] * w11;
                    }

                    // Bilinear warp coordinates for frame 1 -> [7..10]=wx1, [10..14]=wf1
                    let gx1 = (x as f32 + f1x).clamp(0.0, (ENC_W - 1) as f32 - 1e-4);
                    let gy1 = (y as f32 + f1y).clamp(0.0, (ENC_H - 1) as f32 - 1e-4);
                    let ix1 = gx1 as usize; let iy1 = gy1 as usize;
                    let wx1 = gx1 - ix1 as f32; let wy1 = gy1 - iy1 as f32;
                    let v00 = (1.0 - wx1) * (1.0 - wy1); let v01 = wx1 * (1.0 - wy1);
                    let v10 = (1.0 - wx1) * wy1; let v11 = wx1 * wy1;
                    let j00 = iy1 * ENC_W + ix1; let j10 = j00 + ENC_W;
                    for c in 0..3 {
                        let base = c * hw_hi;
                        self.b1_in[(7 + c) * hw_hi + p] = self.x_curr[base + j00] * v00 + self.x_curr[base + j00 + 1] * v01
                                                        + self.x_curr[base + j10] * v10 + self.x_curr[base + j10 + 1] * v11;
                    }
                    for c in 0..4 {
                        let base = c * hw_hi;
                        self.b1_in[(10 + c) * hw_hi + p] = self.f_curr[base + j00] * v00 + self.f_curr[base + j00 + 1] * v01
                                                         + self.f_curr[base + j10] * v10 + self.f_curr[base + j10 + 1] * v11;
                    }
                }
            }
            // Nearest-2x upscale for 8 feat channels -> [16..24]
            for c in 0..8 {
                let s_base = (5 + c) * hw_mid;
                let d_base = (16 + c) * hw_hi;
                for y in 0..ENC_H {
                    let sr = s_base + (y >> 1) * FLOW_W;
                    let dr = d_base + y * ENC_W;
                    for x in 0..ENC_W {
                        self.b1_in[dr + x] = self.b0_d2s[sr + (x >> 1)];
                    }
                }
            }

            // 5. Run rife_block1 on XDNA 2 NPU -> [1, 52, 112, 192]
            unsafe {
                Self::run_single_raw(
                    self.api, self.mem_info, self.sess_b1,
                    &self.b1_in_name, &self.b1_out_name,
                    &mut self.b1_in, &[1, 28, ENC_H as i64, ENC_W as i64], &mut self.b1_raw,
                )?;
            }

            // Combine block0 + 2x2-averaged block1 delta directly into native 192x112 flow_uv & mask!
            for oidx in 0..hw_mid {
                let fbase = oidx * 4;
                let avg_d = |ch: usize| -> f32 {
                    0.25 * (self.b1_raw[(ch * 4) * hw_mid + oidx]
                          + self.b1_raw[(ch * 4 + 1) * hw_mid + oidx]
                          + self.b1_raw[(ch * 4 + 2) * hw_mid + oidx]
                          + self.b1_raw[(ch * 4 + 3) * hw_mid + oidx])
                };
                self.flow_uv[fbase]     = (self.b0_d2s[0 * hw_mid + oidx] + avg_d(0) * 0.5) * inv_w;
                self.flow_uv[fbase + 1] = (self.b0_d2s[1 * hw_mid + oidx] + avg_d(1) * 0.5) * inv_h;
                self.flow_uv[fbase + 2] = (self.b0_d2s[2 * hw_mid + oidx] + avg_d(2) * 0.5) * inv_w;
                self.flow_uv[fbase + 3] = (self.b0_d2s[3 * hw_mid + oidx] + avg_d(3) * 0.5) * inv_h;
                let m_raw = (self.b0_d2s[4 * hw_mid + oidx] + avg_d(4)).clamp(-10.0, 10.0);
                self.mask[oidx] = 1.0 / (1.0 + (-m_raw).exp());
            }
        } else {
            for y in 0..B0_LOW_H {
                for x in 0..B0_LOW_W {
                    let src_idx = y * B0_LOW_W + x;
                    for sy in 0..2 {
                        let oy = y * 2 + sy;
                        for sx in 0..2 {
                            let ox = x * 2 + sx;
                            let sub = sy * 2 + sx;
                            let oidx = oy * FLOW_W + ox;
                            let fbase = oidx * 4;
                            self.flow_uv[fbase]     = self.b0_raw[(0 * 4 + sub) * hw_low + src_idx] * inv_w;
                            self.flow_uv[fbase + 1] = self.b0_raw[(1 * 4 + sub) * hw_low + src_idx] * inv_h;
                            self.flow_uv[fbase + 2] = self.b0_raw[(2 * 4 + sub) * hw_low + src_idx] * inv_w;
                            self.flow_uv[fbase + 3] = self.b0_raw[(3 * 4 + sub) * hw_low + src_idx] * inv_h;
                            let m_raw = self.b0_raw[(4 * 4 + sub) * hw_low + src_idx].clamp(-10.0, 10.0);
                            self.mask[oidx] = 1.0 / (1.0 + (-m_raw).exp());
                        }
                    }
                }
            }
        }

        self.last_pair_a = self.prev_frame_id;
        self.last_pair_b = frame_id;
        std::mem::swap(&mut self.x_prev, &mut self.x_curr);
        std::mem::swap(&mut self.f_prev, &mut self.f_curr);
        self.prev_frame_id = frame_id;
        Ok(true)
    }
}

impl Drop for NpuFlowEngine {
    fn drop(&mut self) {
        unsafe {
            let rel_sess: unsafe extern "system" fn(OrtSessionPtr) = std::mem::transmute(*self.api.add(IDX_RELEASE_SESSION));
            let rel_mem: unsafe extern "system" fn(OrtMemoryInfoPtr) = std::mem::transmute(*self.api.add(IDX_RELEASE_MEMORY_INFO));
            let rel_env: unsafe extern "system" fn(OrtEnvPtr) = std::mem::transmute(*self.api.add(IDX_RELEASE_ENV));
            if !self.sess_enc.is_null() { rel_sess(self.sess_enc); }
            if !self.sess_b0.is_null() { rel_sess(self.sess_b0); }
            if !self.sess_b1.is_null() { rel_sess(self.sess_b1); }
            if !self.mem_info.is_null() { rel_mem(self.mem_info); }
            if !self.env.is_null() { rel_env(self.env); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_meta_accepts_valid_float32_buffer() {
        assert!(NpuFlowEngine::validate_tensor_meta(1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1024, 1024, true, "out").is_ok());
    }

    #[test]
    fn tensor_meta_rejects_short_or_wrong_type_or_null() {
        assert!(NpuFlowEngine::validate_tensor_meta(0, 1, 1024, 1024, true, "out").is_err());
        assert!(NpuFlowEngine::validate_tensor_meta(1, 16, 1024, 1024, true, "out").is_err()); // bfloat16/int
        assert!(NpuFlowEngine::validate_tensor_meta(1, 1, 512, 1024, true, "out").is_err());
        assert!(NpuFlowEngine::validate_tensor_meta(1, 1, 1024, 1024, false, "out").is_err());
    }
}
