"""Tests for zero-copy CPU DLPack tensor exchange (`CpuTensor` / `as_dlpack`) and live perception getters."""
from __future__ import annotations

import ctypes
import gc

import numpy as np
import pytest


def test_dlpack_struct_abi_layout(po):
    from pyomp import _api as api

    if ctypes.sizeof(ctypes.c_void_p) != 8:
        pytest.skip("64-bit pointer ABI check only")

    assert ctypes.sizeof(api._DLDevice) == 8
    assert api._DLDevice.device_type.offset == 0
    assert api._DLDevice.device_id.offset == 4

    assert ctypes.sizeof(api._DLDataType) == 4
    assert api._DLDataType.code.offset == 0
    assert api._DLDataType.bits.offset == 1
    assert api._DLDataType.lanes.offset == 2

    assert ctypes.sizeof(api._DLTensor) == 48
    assert api._DLTensor.data.offset == 0
    assert api._DLTensor.device.offset == 8
    assert api._DLTensor.ndim.offset == 16
    assert api._DLTensor.dtype.offset == 20
    assert api._DLTensor.shape.offset == 24
    assert api._DLTensor.strides.offset == 32
    assert api._DLTensor.byte_offset.offset == 40

    assert ctypes.sizeof(api._DLManagedTensor) == 64
    assert api._DLManagedTensor.dl_tensor.offset == 0
    assert api._DLManagedTensor.manager_ctx.offset == 48
    assert api._DLManagedTensor.deleter.offset == 56


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.uint8, np.int32, np.int64, np.bool_])
@pytest.mark.parametrize("shape", [(9,), (4, 5), (2, 3, 4), (0, 4)])
def test_dlpack_roundtrip_zero_copy_dtypes_and_ranks(po, dtype, shape):
    src = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape).astype(dtype)
    tensor = po.as_dlpack(src)
    assert isinstance(tensor, po.CpuTensor)
    assert po.as_dlpack(tensor) is tensor
    assert tensor.__dlpack_device__() == (1, 0)
    assert tensor.shape == shape
    assert tensor.dtype == src.dtype

    dst = np.from_dlpack(tensor)
    assert dst.shape == src.shape
    assert dst.dtype == src.dtype
    assert np.array_equal(dst, src)
    if src.size > 0:
        assert dst.ctypes.data == src.ctypes.data
        # Confirm shared backing storage via in-place mutation of src
        flat_idx = (0,) * src.ndim
        orig = src[flat_idx]
        src[flat_idx] = (not orig) if dtype is np.bool_ else dtype(orig + 1)
        assert dst[flat_idx] == src[flat_idx]


def test_dlpack_noncontiguous_view_zero_copy_and_copy_kwarg(po):
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    view = base[::2, 1::2].T
    assert not view.flags.c_contiguous

    tensor = po.as_dlpack(view)
    dst = np.from_dlpack(tensor)
    assert dst.shape == view.shape
    assert dst.dtype == view.dtype
    assert np.array_equal(dst, view)
    assert dst.ctypes.data == view.ctypes.data

    copied = np.from_dlpack(tensor, copy=True)
    assert np.array_equal(copied, view)
    assert copied.ctypes.data != view.ctypes.data


def test_dlpack_lifetime_and_gc_stress(po):
    from pyomp import _api as api

    gc.collect()
    baseline = len(api._DL_ACTIVE)

    # Consumer retains valid data even after source ndarray and CpuTensor are collected
    def _export_and_drop():
        arr = np.linspace(1.0, 64.0, 64, dtype=np.float64).reshape(8, 8)
        return np.from_dlpack(po.as_dlpack(arr))

    kept = _export_and_drop()
    gc.collect()
    assert len(api._DL_ACTIVE) == baseline + 1
    assert np.allclose(kept, np.linspace(1.0, 64.0, 64, dtype=np.float64).reshape(8, 8))
    del kept
    gc.collect()
    assert len(api._DL_ACTIVE) == baseline

    # Repeated consumed round-trips + unconsumed capsules: zero leaks and zero crashes
    for i in range(1500):
        arr = np.full((4, 4), float(i), dtype=np.float32)
        view = np.from_dlpack(po.as_dlpack(arr))
        assert view[0, 0] == float(i)
        del view, arr

    for _ in range(500):
        arr = np.ones((6, 6, 4), dtype=np.uint8)
        cap = po.as_dlpack(arr).__dlpack__()
        del cap, arr

    gc.collect()
    assert len(api._DL_ACTIVE) == baseline


def test_dlpack_error_handling(po):
    arr = np.zeros((2, 2), dtype=np.float64)
    t = po.as_dlpack(arr)
    with pytest.raises(ValueError):
        t.__dlpack__(stream=1)
    with pytest.raises(BufferError):
        t.__dlpack__(dl_device=(2, 0))
    with pytest.raises(TypeError):
        po.as_dlpack(np.array(["abc", "def"]))


def test_stepper_perception_graceful_none_without_sensors(po):
    m = po.load_example("pendulum")
    s = m.stepper()
    assert s.sensor_names() == []
    assert s.camera_rgba("Cam") is None
    assert s.camera_depth("Depth") is None
    assert s.lidar_points("Lidar") is None

    s.step(n=5)
    assert s.sensor_names() == []
    assert s.camera_rgba("Cam") is None
    assert s.camera_depth("Depth") is None
    assert s.lidar_points("Lidar") is None


def test_vec_env_perception_and_dlpack_stacked_observations(po):
    m = po.load_example("pendulum")
    ve = m.vec_env(num_envs=4)

    assert ve.sensor_names() == []
    assert ve.camera_rgba("Cam") == [None, None, None, None]
    assert ve.camera_depth("Depth") == [None, None, None, None]
    assert ve.lidar_points("Lidar") == [None, None, None, None]

    obs0, info0 = ve.reset(seed=3)
    assert info0["in_place_reset"].all()
    obs1, _, _, _, _ = ve.step(None)
    assert obs1.shape == (4, len(ve.observation_names))
    assert obs1.dtype == np.float64

    dl = po.as_dlpack(obs1)
    assert dl.__dlpack_device__() == (1, 0)
    view = np.from_dlpack(dl)
    assert view.shape == obs1.shape
    assert view.dtype == obs1.dtype
    assert view.ctypes.data == obs1.ctypes.data
    assert np.array_equal(view, obs1)
