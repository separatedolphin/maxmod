"""Python bindings to C++20 libmaxmod_core.so hardware profiler, .mmpack validator, and router."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

CORE_LIB_CANDIDATES = [
    Path("/home/ruti/dev/maxmod/engine/build/libmaxmod_core.so"),
    Path("/home/ruti/dev/maxmod/engine/build/libmaxmod_core.dylib"),
]


class _HwCapsC(ctypes.Structure):
    _fields_ = [
        ("backend_kind", ctypes.c_int),
        ("device_name", ctypes.c_char * 128),
        ("gpu_vram_total_gib", ctypes.c_double),
        ("gpu_vram_free_gib", ctypes.c_double),
        ("host_ram_total_gib", ctypes.c_double),
        ("host_ram_avail_gib", ctypes.c_double),
        ("unified_memory", ctypes.c_int),
        ("cpu_physical_cores", ctypes.c_int),
        ("cpu_logical_threads", ctypes.c_int),
        ("ssd_seq_bw_gbps", ctypes.c_double),
        ("ssd_rand_lat_us", ctypes.c_double),
        ("dual_nvme_detected", ctypes.c_int),
    ]


class _TierCfgC(ctypes.Structure):
    _fields_ = [
        ("profile_id", ctypes.c_int),
        ("profile_name", ctypes.c_char * 64),
        ("vram_slots", ctypes.c_int),
        ("ram_int5_slots", ctypes.c_int),
        ("ram_q4_slots", ctypes.c_int),
        ("mtp_vram_slots", ctypes.c_int),
        ("cpu_threads", ctypes.c_int),
        ("enable_mtp", ctypes.c_int),
        ("mtp_drafts", ctypes.c_int),
        ("enable_mep", ctypes.c_int),
        ("mep_k", ctypes.c_int),
        ("mep_min_prob", ctypes.c_float),
        ("mep_auto_miss_thresh", ctypes.c_float),
        ("sim_nvme_bw_gbps", ctypes.c_double),
        ("sim_nvme_lat_us", ctypes.c_double),
    ]


@dataclass
class HardwareProfile:
    backend_kind: int
    device_name: str
    gpu_vram_total_gib: float
    gpu_vram_free_gib: float
    host_ram_total_gib: float
    host_ram_avail_gib: float
    unified_memory: bool
    cpu_physical_cores: int
    cpu_logical_threads: int
    ssd_seq_bw_gbps: float
    ssd_rand_lat_us: float
    dual_nvme_detected: bool


@dataclass
class TierSelection:
    profile_id: int
    profile_name: str
    vram_slots: int
    ram_int5_slots: int
    ram_q4_slots: int
    mtp_vram_slots: int
    cpu_threads: int
    enable_mtp: bool
    mtp_drafts: int
    enable_mep: bool
    mep_k: int
    mep_min_prob: float
    mep_auto_miss_thresh: float
    sim_nvme_bw_gbps: float
    sim_nvme_lat_us: float


_CORE_LIB: Optional[ctypes.CDLL] = None


def get_core_lib() -> ctypes.CDLL:
    global _CORE_LIB
    if _CORE_LIB is not None:
        return _CORE_LIB
    for p in CORE_LIB_CANDIDATES:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            lib.mm_probe_hardware.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(_HwCapsC)]
            lib.mm_select_tier_config.argtypes = [
                ctypes.POINTER(_HwCapsC),
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.POINTER(_TierCfgC),
            ]
            lib.mm_validate_mmpack.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
            lib.mm_validate_mmpack.restype = ctypes.c_int
            lib.mm_tier_mgr_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.mm_tier_mgr_create.restype = ctypes.c_void_p
            lib.mm_tier_mgr_destroy.argtypes = [ctypes.c_void_p]
            lib.mm_route_elastic_step.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.mm_route_elastic_step.restype = ctypes.c_int
            _CORE_LIB = lib
            return lib
    raise FileNotFoundError(f"libmaxmod_core not found in {CORE_LIB_CANDIDATES}")


def probe_hardware(probe_file: str = "", ssd_bench_ms: int = 200) -> HardwareProfile:
    lib = get_core_lib()
    c_caps = _HwCapsC()
    lib.mm_probe_hardware(probe_file.encode(), int(ssd_bench_ms), ctypes.byref(c_caps))
    # Enrich CUDA VRAM live via torch if core was built without direct cudart linkage
    dev_name = c_caps.device_name.decode("utf-8", errors="replace")
    vram_tot = float(c_caps.gpu_vram_total_gib)
    vram_free = float(c_caps.gpu_vram_free_gib)
    try:
        import torch

        if torch.cuda.is_available():
            free_b, tot_b = torch.cuda.mem_get_info()
            vram_tot = tot_b / (1024 ** 3)
            vram_free = free_b / (1024 ** 3)
            dev_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return HardwareProfile(
        backend_kind=int(c_caps.backend_kind),
        device_name=dev_name,
        gpu_vram_total_gib=round(vram_tot, 2),
        gpu_vram_free_gib=round(vram_free, 2),
        host_ram_total_gib=round(float(c_caps.host_ram_total_gib), 2),
        host_ram_avail_gib=round(float(c_caps.host_ram_avail_gib), 2),
        unified_memory=bool(c_caps.unified_memory),
        cpu_physical_cores=int(c_caps.cpu_physical_cores),
        cpu_logical_threads=int(c_caps.cpu_logical_threads),
        ssd_seq_bw_gbps=round(float(c_caps.ssd_seq_bw_gbps), 2),
        ssd_rand_lat_us=round(float(c_caps.ssd_rand_lat_us), 1),
        dual_nvme_detected=bool(c_caps.dual_nvme_detected),
    )


def select_tier_config(hw: HardwareProfile, arch: str, profile: str = "auto") -> TierSelection:
    lib = get_core_lib()
    c_caps = _HwCapsC(
        backend_kind=hw.backend_kind,
        device_name=hw.device_name.encode()[:127],
        gpu_vram_total_gib=hw.gpu_vram_total_gib,
        gpu_vram_free_gib=hw.gpu_vram_free_gib,
        host_ram_total_gib=hw.host_ram_total_gib,
        host_ram_avail_gib=hw.host_ram_avail_gib,
        unified_memory=int(hw.unified_memory),
        cpu_physical_cores=hw.cpu_physical_cores,
        cpu_logical_threads=hw.cpu_logical_threads,
        ssd_seq_bw_gbps=hw.ssd_seq_bw_gbps,
        ssd_rand_lat_us=hw.ssd_rand_lat_us,
        dual_nvme_detected=int(hw.dual_nvme_detected),
    )
    arch_id = 2 if "qwen4" in arch.lower() else 1
    c_cfg = _TierCfgC()
    lib.mm_select_tier_config(ctypes.byref(c_caps), arch_id, profile.encode(), ctypes.byref(c_cfg))
    return TierSelection(
        profile_id=int(c_cfg.profile_id),
        profile_name=c_cfg.profile_name.decode("utf-8", errors="replace"),
        vram_slots=int(c_cfg.vram_slots),
        ram_int5_slots=int(c_cfg.ram_int5_slots),
        ram_q4_slots=int(c_cfg.ram_q4_slots),
        mtp_vram_slots=int(c_cfg.mtp_vram_slots),
        cpu_threads=int(c_cfg.cpu_threads),
        enable_mtp=bool(c_cfg.enable_mtp),
        mtp_drafts=int(c_cfg.mtp_drafts),
        enable_mep=bool(c_cfg.enable_mep),
        mep_k=int(c_cfg.mep_k),
        mep_min_prob=float(c_cfg.mep_min_prob),
        mep_auto_miss_thresh=float(c_cfg.mep_auto_miss_thresh),
        sim_nvme_bw_gbps=float(c_cfg.sim_nvme_bw_gbps),
        sim_nvme_lat_us=float(c_cfg.sim_nvme_lat_us),
    )


def validate_mmpack_native(pack_dir: str | Path) -> tuple[bool, str]:
    lib = get_core_lib()
    err = ctypes.create_string_buffer(512)
    rc = lib.mm_validate_mmpack(str(pack_dir).encode(), err, 512)
    return rc == 0, err.value.decode("utf-8", errors="replace")
