mod dxgi;

use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::IDXGIOutputDuplication;

pub use dxgi::Desktop;

pub struct Frame {
    texture: ID3D11Texture2D,
    pub width: u32,
    pub height: u32,
    pub qpc: i64,
    owner: IDXGIOutputDuplication,
}

impl Frame {
    pub fn copy_to(&self, ctx: &ID3D11DeviceContext, target: &ID3D11Texture2D) {
        unsafe { ctx.CopyResource(target, &self.texture) }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        unsafe { let _ = self.owner.ReleaseFrame(); }
    }
}
