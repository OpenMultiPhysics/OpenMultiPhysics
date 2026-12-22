//! Host-device buffer upload and synchronous/asynchronous readback helpers.

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Host staging helpers around CubeCL `Client`.
pub struct HostStaging;

impl HostStaging {
    /// Allocates and uploads raw bytes to the device.
    pub fn upload_bytes(client: &Client, bytes: &[u8]) -> Handle {
        client.create_from_slice(bytes)
    }

    /// Allocates and uploads a typed `CubeElement` slice to the device.
    pub fn upload_slice<T: CubeElement>(client: &Client, data: &[T]) -> Handle {
        client.create_from_slice(T::as_bytes(data))
    }

    /// Overwrites an existing device buffer in place from host bytes.
    pub fn write_bytes(client: &Client, handle: &Handle, bytes: &[u8]) {
        client.write(handle, Bytes::from_bytes_vec(bytes.to_vec()));
    }

    /// Synchronously reads a single device buffer back to host bytes.
    pub fn read_sync(client: &Client, handle: Handle) -> Result<Vec<u8>, String> {
        client.read_one(handle).map(|bytes| bytes.to_vec()).map_err(|err| format!("device read_one failed: {err:?}"))
    }

    /// Asynchronously reads multiple device buffers back to host bytes.
    pub async fn read_async(client: &Client, handles: Vec<Handle>) -> Result<Vec<Vec<u8>>, String> {
        client
            .read_async(handles)
            .await
            .map(|list| list.into_iter().map(|bytes| bytes.to_vec()).collect())
            .map_err(|err| format!("device read_async failed: {err:?}"))
    }

    /// Blocks on `read_async` to fetch multiple device buffers cleanly.
    #[cfg(feature = "wgpu")]
    pub fn read_many_sync(client: &Client, handles: Vec<Handle>) -> Result<Vec<Vec<u8>>, String> {
        pollster::block_on(Self::read_async(client, handles))
    }

    /// Synchronously reads a single device buffer and casts it to `Vec<T>`.
    pub fn read_typed<T: CubeElement>(client: &Client, handle: Handle) -> Result<Vec<T>, String> {
        let bytes = Self::read_sync(client, handle)?;
        Ok(T::from_bytes(&bytes).to_vec())
    }

    /// Blocks until all previously enqueued work on `client` completes.
    #[cfg(feature = "wgpu")]
    pub fn sync(client: &Client) -> Result<(), String> {
        pollster::block_on(client.sync()).map_err(|err| format!("device sync failed: {err:?}"))
    }
}
