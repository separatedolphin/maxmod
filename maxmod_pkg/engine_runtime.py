"""
Unified MaxMod Serving Runtime
==============================
Wraps both Qwen4-35B-A3B (55B w/ 20.5B PLE + Native 31-key MTP-2 via libmaxmod_qwen4_mtp.so)
and Qwen3.6-35B-A3B (35B w/ MTP-2 via libmaxmod_5gb_v14.so) behind a single clean interface:
  - Auto hardware profiling & P1/P2/P3 tier selection via C++20 libmaxmod_core.so
  - Phase 1 Elastic Routing + Phase 2 MEP Async Prefetch + Phase 3 ES Per-Layer Profiles
  - M2 Native MTP-2 Speculative Decode for BOTH models
  - KV + GDN + PLE Prefix Caching (live prefix extension + host RAM prefix snapshots)
  - Streaming token generator with live telemetry metrics
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import resource
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/home/ruti/dev/maxmod")
import qwen36_stream as qs
from maxmod_pkg.hardware import HardwareProfile, TierSelection, probe_hardware, select_tier_config
from maxmod_pkg.mmpack import MmpackInfo, load_mmpack

LIB_QWEN4_MTP = Path("/home/ruti/dev/maxmod/engine/build/libmaxmod_qwen4_mtp.so")
LIB_QWEN36_V14 = Path("/home/ruti/dev/maxmod/libmaxmod_5gb_v14.so")


def _ptr(t: Optional[torch.Tensor]) -> ctypes.c_void_p:
    return ctypes.c_void_p(0) if t is None else ctypes.c_void_p(t.data_ptr())


def get_proc_rss_gib() -> float:
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def get_gpu_used_gib() -> float:
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        return (total_b - free_b) / (1024.0 ** 3)
    except Exception:
        return 0.0


def sample_next_token(
    logits: np.ndarray,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 40,
    repetition_penalty: float = 1.0,
    recent_tokens: Optional[List[int]] = None,
) -> int:
    if repetition_penalty != 1.0 and recent_tokens:
        logits = logits.copy()
        for tok in set(recent_tokens[-64:]):
            if 0 <= tok < logits.shape[0]:
                if logits[tok] > 0:
                    logits[tok] /= repetition_penalty
                else:
                    logits[tok] *= repetition_penalty
    if temperature <= 1e-4:
        return int(np.argmax(logits))
    scaled = logits.astype(np.float64) / float(temperature)
    if top_k > 0 and top_k < scaled.shape[0]:
        idx = np.argpartition(scaled, -top_k)[-top_k:]
        sub = scaled[idx]
    else:
        idx = np.arange(scaled.shape[0])
        sub = scaled
    sub = sub - np.max(sub)
    probs = np.exp(sub)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        csum = np.cumsum(probs[order])
        keep = csum <= top_p
        keep[0] = True
        order = order[keep]
        idx = idx[order]
        probs = probs[order]
        probs /= np.sum(probs)
    return int(np.random.choice(idx, p=probs))


class Qwen4MtpBackend:
    """Wrapper for libmaxmod_qwen4_mtp.so (55B Qwen4 + 20.5B PLE + Native 31-key MTP-2 + Prefix Snapshots)."""

    def __init__(
        self,
        pack: MmpackInfo,
        tier_cfg: TierSelection,
        max_seq: int = 8192,
        enable_mtp: bool = True,
        use_short_draft_lm: bool = True,
        vram_q4: bool = False,
        ram_q2_slots: int = 0,
        ram_q1_slots: int = 0,
        q2_bin_path: str = "",
        q1_bin_path: str = "",
    ):
        t0 = time.perf_counter()
        self.pack = pack
        self.tier_cfg = tier_cfg
        self.ram_q2_slots = int(ram_q2_slots)
        self.ram_q1_slots = int(ram_q1_slots)
        self.q2_bin_path = str(q2_bin_path or "")
        self.q1_bin_path = str(q1_bin_path or "")
        self.max_seq = max_seq
        self.dev = torch.device("cuda")
        self.lib = ctypes.CDLL(str(LIB_QWEN4_MTP))
        self._setup_ctypes()
        self._keep: List[torch.Tensor] = []

        def keep(t: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype)
            t = t.to(self.dev).contiguous()
            self._keep.append(t)
            return t

        core_path = pack.resolve("core")
        embed_path = pack.resolve("embed")
        experts_path = pack.resolve("experts_prog")
        ple_meta = pack.ple_meta

        st = torch.load(core_path, map_location="cpu", weights_only=False)
        self.cfg = qs.Qwen36Config(**st["cfg"])

        pm = st["ple_meta"]
        pc = st["ple_core"]
        fm = st["final_mixer"]

        ple_mult = (ctypes.c_int64 * 3)(*pm["layer_multipliers"])
        ple_off = (ctypes.c_int64 * 16)(*pm["ngram_heads_offsets"])
        ple_voc = (ctypes.c_int64 * 16)(*pm["ngram_heads_vocab_sizes"])

        pk_q, pk_s = keep(pc["ple.key_proj.weight"][0], torch.int8), keep(pc["ple.key_proj.weight"][1], torch.float16)
        pv_q, pv_s = keep(pc["ple.value_proj.weight"][0], torch.int8), keep(pc["ple.value_proj.weight"][1], torch.float16)
        p_nk = keep(pc["ple.norm_key.weight"], torch.bfloat16)
        p_nq = keep(pc["ple.norm_query.weight"], torch.bfloat16)
        p_nc = keep(pc["ple.norm_conv.weight"], torch.bfloat16)
        p_cw = keep(pc["ple.conv1d.weight"].squeeze(1), torch.bfloat16)

        fm_n = keep(fm["hc_norm"], torch.bfloat16)
        fm_dq, fm_ds = keep(fm["down"][0], torch.int8), keep(fm["down"][1], torch.float16)
        fm_uq, fm_us = keep(fm["up"][0], torch.int8), keep(fm["up"][1], torch.float16)
        lm_q, lm_s = keep(st["lm_head"][0], torch.int8), keep(st["lm_head"][1], torch.float16)
        cos_all, sin_all = qs.build_rope_cos_sin(max_seq, self.cfg, self.dev, torch.float32)
        cos_all, sin_all = keep(cos_all.squeeze(0), torch.float32), keep(sin_all.squeeze(0), torch.float32)

        ple0 = ple_meta.get("part0") or pm["ple_part0"]
        ple1 = ple_meta.get("part1") or pm["ple_part1"]

        self.handle = self.lib.q4_v14_create(
            self.cfg.num_hidden_layers, self.cfg.hidden_size, self.cfg.vocab_size, max_seq,
            float(self.cfg.rms_norm_eps),
            str(experts_path).encode(), str(embed_path).encode(),
            str(ple0).encode(), str(ple1).encode(),
            int(pm["rows_per_shard"]), int(pm["eos_token_id"]),
            ple_mult, ple_off, ple_voc,
            _ptr(pk_q), _ptr(pk_s), _ptr(pv_q), _ptr(pv_s),
            _ptr(p_nk), _ptr(p_nq), _ptr(p_nc), _ptr(p_cw),
            _ptr(fm_n), _ptr(fm_dq), _ptr(fm_ds), _ptr(fm_uq), _ptr(fm_us),
            _ptr(lm_q), _ptr(lm_s), _ptr(cos_all), _ptr(sin_all),
            (-tier_cfg.vram_slots if vram_q4 else tier_cfg.vram_slots),
            tier_cfg.ram_int5_slots, tier_cfg.ram_q4_slots, tier_cfg.cpu_threads,
        )
        if not self.handle:
            raise RuntimeError("q4_v14_create failed")

        for l in range(self.cfg.num_hidden_layers):
            lc = st["layers"][l]
            is_fa = 1 if self.cfg.layer_types[l] == "full_attention" else 0
            ah_n = keep(lc["attn_hyper_connection.hc_norm.weight"], torch.bfloat16)
            ah_dq, ah_ds = keep(lc["attn_hyper_connection.input_mix_weight_down.weight"][0], torch.int8), keep(lc["attn_hyper_connection.input_mix_weight_down.weight"][1], torch.float16)
            ah_uq, ah_us = keep(lc["attn_hyper_connection.input_mix_weight_up.weight"][0], torch.int8), keep(lc["attn_hyper_connection.input_mix_weight_up.weight"][1], torch.float16)
            ah_inj = keep(lc["attn_hyper_connection.block_inject_weight.weight"], torch.bfloat16)

            mh_n = keep(lc["mlp_hyper_connection.hc_norm.weight"], torch.bfloat16)
            mh_dq, mh_ds = keep(lc["mlp_hyper_connection.input_mix_weight_down.weight"][0], torch.int8), keep(lc["mlp_hyper_connection.input_mix_weight_down.weight"][1], torch.float16)
            mh_uq, mh_us = keep(lc["mlp_hyper_connection.input_mix_weight_up.weight"][0], torch.int8), keep(lc["mlp_hyper_connection.input_mix_weight_up.weight"][1], torch.float16)
            mh_inj = keep(lc["mlp_hyper_connection.block_inject_weight.weight"], torch.bfloat16)

            if not is_fa:
                p0, p1 = keep(lc["linear_attn.in_proj_qkv.weight"][0], torch.int8), keep(lc["linear_attn.in_proj_qkv.weight"][1], torch.float16)
                p2, p3 = keep(lc["linear_attn.in_proj_z.weight"][0], torch.int8), keep(lc["linear_attn.in_proj_z.weight"][1], torch.float16)
                p4, p5 = keep(lc["linear_attn.out_proj.weight"][0], torch.int8), keep(lc["linear_attn.out_proj.weight"][1], torch.float16)
                p6, p7 = keep(lc["linear_attn.in_proj_a.weight"], torch.bfloat16), keep(lc["linear_attn.in_proj_b.weight"], torch.bfloat16)
                p8 = keep(lc["linear_attn.conv1d.weight"].squeeze(1), torch.bfloat16)
                p9, p10, p11 = keep(lc["linear_attn.A_log"], torch.float32), keep(lc["linear_attn.dt_bias"], torch.float32), keep(lc["linear_attn.norm.weight"], torch.float32)
            else:
                p0, p1 = keep(lc["self_attn.q_proj.weight"][0], torch.int8), keep(lc["self_attn.q_proj.weight"][1], torch.float16)
                p2, p3 = keep(lc["self_attn.k_proj.weight"][0], torch.int8), keep(lc["self_attn.k_proj.weight"][1], torch.float16)
                p4, p5 = keep(lc["self_attn.v_proj.weight"][0], torch.int8), keep(lc["self_attn.v_proj.weight"][1], torch.float16)
                p6, p7 = keep(lc["self_attn.o_proj.weight"][0], torch.int8), keep(lc["self_attn.o_proj.weight"][1], torch.float16)
                p8, p9 = keep(lc["self_attn.q_norm.weight"], torch.bfloat16), keep(lc["self_attn.k_norm.weight"], torch.bfloat16)
                p10 = p11 = None

            sgq, sgs = keep(lc["mlp.shared_expert.gate_proj.weight"][0], torch.int8), keep(lc["mlp.shared_expert.gate_proj.weight"][1], torch.float16)
            suq, sus = keep(lc["mlp.shared_expert.up_proj.weight"][0], torch.int8), keep(lc["mlp.shared_expert.up_proj.weight"][1], torch.float16)
            sdq, sds = keep(lc["mlp.shared_expert.down_proj.weight"][0], torch.int8), keep(lc["mlp.shared_expert.down_proj.weight"][1], torch.float16)
            sh_g = keep(lc["mlp.shared_expert_gate.weight"], torch.bfloat16)
            rw = keep(lc["mlp.gate.weight"], torch.bfloat16)

            self.lib.q4_v14_set_layer(
                self.handle, l, is_fa,
                _ptr(ah_n), _ptr(ah_dq), _ptr(ah_ds), _ptr(ah_uq), _ptr(ah_us), _ptr(ah_inj),
                _ptr(mh_n), _ptr(mh_dq), _ptr(mh_ds), _ptr(mh_uq), _ptr(mh_us), _ptr(mh_inj),
                _ptr(p0), _ptr(p1), _ptr(p2), _ptr(p3), _ptr(p4), _ptr(p5), _ptr(p6), _ptr(p7),
                _ptr(p8), _ptr(p9), _ptr(p10), _ptr(p11),
                _ptr(sgq), _ptr(sgs), _ptr(suq), _ptr(sus), _ptr(sdq), _ptr(sds),
                _ptr(sh_g), _ptr(rw),
            )
        del st

        # M2: Load Qwen4 native 31-key MTP head if present
        self.mtp_loaded = False
        mtp_path = pack.resolve("mtp")
        if enable_mtp and mtp_path and mtp_path.exists():
            m = torch.load(mtp_path, map_location="cpu", weights_only=False)
            exp_host = m["experts_int4_g32"].contiguous()
            self.lib.q4_v14_set_mtp(
                self.handle,
                _ptr(keep(m["mtp.pre_fc_norm_embedding.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.pre_fc_norm_hidden.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.fc_embedding.weight"][0], torch.int8)), _ptr(keep(m["mtp.fc_embedding.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.fc_hidden.weight"][0], torch.int8)), _ptr(keep(m["mtp.fc_hidden.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.attn_hyper_connection.hc_norm.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"][0], torch.int8)),
                _ptr(keep(m["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"][0], torch.int8)),
                _ptr(keep(m["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.layers.0.mlp_hyper_connection.hc_norm.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"][0], torch.int8)),
                _ptr(keep(m["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"][0], torch.int8)),
                _ptr(keep(m["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.hyper_connection_mixer.hc_norm.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.hyper_connection_mixer.input_mix_weight_down.weight"][0], torch.int8)),
                _ptr(keep(m["mtp.hyper_connection_mixer.input_mix_weight_down.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.hyper_connection_mixer.input_mix_weight_up.weight"][0], torch.int8)),
                _ptr(keep(m["mtp.hyper_connection_mixer.input_mix_weight_up.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.self_attn.q_proj.weight"][0], torch.int8)), _ptr(keep(m["mtp.layers.0.self_attn.q_proj.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.self_attn.k_proj.weight"][0], torch.int8)), _ptr(keep(m["mtp.layers.0.self_attn.k_proj.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.self_attn.v_proj.weight"][0], torch.int8)), _ptr(keep(m["mtp.layers.0.self_attn.v_proj.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.self_attn.o_proj.weight"][0], torch.int8)), _ptr(keep(m["mtp.layers.0.self_attn.o_proj.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.self_attn.q_norm.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.layers.0.self_attn.k_norm.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.layers.0.mlp.shared_expert.gate_proj.weight"][0], torch.int8)), _ptr(keep(m["mtp.layers.0.mlp.shared_expert.gate_proj.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.mlp.shared_expert.up_proj.weight"][0], torch.int8)), _ptr(keep(m["mtp.layers.0.mlp.shared_expert.up_proj.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.mlp.shared_expert.down_proj.weight"][0], torch.int8)), _ptr(keep(m["mtp.layers.0.mlp.shared_expert.down_proj.weight"][1], torch.float16)),
                _ptr(keep(m["mtp.layers.0.mlp.shared_expert_gate.weight"], torch.bfloat16)),
                _ptr(keep(m["mtp.layers.0.mlp.gate.weight"], torch.bfloat16)),
                _ptr(exp_host),
                int(tier_cfg.mtp_vram_slots),
            )
            if use_short_draft_lm and "lm_head_short32k" in m:
                sq, ss, sids = m["lm_head_short32k"]
                self.lib.q4_v14_set_short_draft_lm(
                    self.handle, int(sids.numel()),
                    _ptr(keep(sq, torch.int8)), _ptr(keep(ss, torch.float16)), _ptr(keep(sids, torch.int32)),
                )
            del exp_host, m
            self.mtp_loaded = True

        # Load 3-tier pools from hot_profile.json
        hot_p = pack.resolve("hot_profile")
        self._load_tiers(hot_p)

        # Load MEP sidecar if available
        mep_p = pack.resolve("mep_sidecar")
        self.mep_loaded = False
        if mep_p and mep_p.exists():
            if self.lib.q4_v14_load_mep_sidecar(self.handle, str(mep_p).encode()) == 0:
                self.mep_loaded = True
                self.set_mep_prefetch(
                    tier_cfg.enable_mep, tier_cfg.mep_k, tier_cfg.mep_min_prob, tier_cfg.mep_auto_miss_thresh
                )

        if tier_cfg.sim_nvme_bw_gbps > 0 or tier_cfg.sim_nvme_lat_us > 0:
            self.set_nvme_sim(tier_cfg.sim_nvme_bw_gbps, tier_cfg.sim_nvme_lat_us)

        # Apply validated ES profile for selected tier profile
        es_profiles = pack.load_es_profiles()
        es = es_profiles.get(tier_cfg.profile_name)
        if es:
            self.set_tier_routing_arrays(
                bool(es.get("enabled", True)),
                int(es.get("core_k", 4)),
                es["bias_t2"], es["bias_t3"], es["margin_t2"], es["margin_t3"], es["drop_t3_w_thresh"],
                float(es.get("cold_q4_thresh", 0.14)),
                bool(es.get("force_plane_a", False)),
            )

        self._logits_buf = np.empty(self.cfg.vocab_size, dtype=np.float32)
        self.load_time_s = time.perf_counter() - t0

    def _setup_ctypes(self):
        c = self.lib
        vp, i32, i64, f32, f64, cp = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float, ctypes.c_double, ctypes.c_char_p
        c.q4_v14_create.restype = vp
        c.q4_v14_create.argtypes = [
            i32, i32, i32, i32, f32,
            cp, cp, cp, cp,
            i64, i64,
            ctypes.POINTER(i64), ctypes.POINTER(i64), ctypes.POINTER(i64),
            vp, vp, vp, vp, vp, vp, vp, vp,
            vp, vp, vp, vp, vp,
            vp, vp, vp, vp,
            i32, i32, i32, i32,
        ]
        c.q4_v14_set_layer.argtypes = [vp, i32, i32] + [vp] * 32
        c.q4_v14_set_mtp.argtypes = [vp] * 43 + [i32]
        c.q4_v14_set_short_draft_lm.argtypes = [vp, i32, vp, vp, vp]
        c.q4_v14_load_tiers.argtypes = [
            vp,
            ctypes.POINTER(i32), ctypes.POINTER(i32), i32,
            ctypes.POINTER(i32), ctypes.POINTER(i32), i32,
            ctypes.POINTER(i32), ctypes.POINTER(i32), i32,
        ]
        c.q4_v14_setup_lowbit_pools.argtypes = [vp, i32, i32, cp, cp]
        c.q4_v14_load_lowbit_experts.argtypes = [
            vp,
            ctypes.POINTER(i32), ctypes.POINTER(i32), i32,
            ctypes.POINTER(i32), ctypes.POINTER(i32), i32,
        ]
        c.q4_v14_set_nvme_quant_mode.argtypes = [vp, i32]
        c.q4_v14_set_nvme_sim.argtypes = [vp, f64, f64]
        c.q4_v14_set_tier_routing.argtypes = [vp, i32, i32, f32, f32, f32, f32, f32, f32, i32]
        c.q4_v14_set_tier_routing_arrays.argtypes = [
            vp, i32, i32,
            ctypes.POINTER(f32), ctypes.POINTER(f32),
            ctypes.POINTER(f32), ctypes.POINTER(f32),
            ctypes.POINTER(f32), f32, i32,
        ]
        c.q4_v14_set_prefill_routing_arrays.argtypes = [
            vp, i32, i32,
            ctypes.POINTER(f32), ctypes.POINTER(f32),
            ctypes.POINTER(f32), ctypes.POINTER(f32),
            ctypes.POINTER(f32), ctypes.POINTER(f32), f32, f32, i32,
        ]
        c.q4_v14_clear_prefill_routing.argtypes = [vp]
        c.q4_v14_get_es_stats.argtypes = [vp, ctypes.POINTER(ctypes.c_uint64)]
        c.q4_v14_eval_prefill_decode_probe.argtypes = [
            vp, ctypes.POINTER(i32), i32, i32, i32, i32, ctypes.POINTER(f64),
        ]
        c.q4_v14_load_mep_sidecar.restype = i32
        c.q4_v14_load_mep_sidecar.argtypes = [vp, cp]
        c.q4_v14_set_mep_prefetch.argtypes = [vp, i32, i32, f32, f32]
        c.q4_v14_reset.argtypes = [vp]
        c.q4_v14_reset_stats.argtypes = [vp]
        c.q4_v14_get_stats.argtypes = [vp, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(f64)]
        c.q4_v14_get_pos.restype = i32
        c.q4_v14_get_pos.argtypes = [vp]
        c.q4_v14_step_token.restype = i32
        c.q4_v14_step_token.argtypes = [vp, i32, i32, i32]
        c.q4_v14_step_batch.restype = i32
        c.q4_v14_step_batch.argtypes = [vp, ctypes.POINTER(i32), i32, i32, i32, ctypes.POINTER(i32)]
        c.q4_v14_spec_step.restype = i32
        c.q4_v14_spec_step.argtypes = [vp, i32, i32, i32, ctypes.POINTER(i32), ctypes.POINTER(i32)]
        c.q4_v14_copy_logits.argtypes = [vp, vp]
        c.q4_v14_copy_logits_slot.argtypes = [vp, i32, vp]
        c.q4_v14_save_snapshot.restype = vp
        c.q4_v14_save_snapshot.argtypes = [vp]
        c.q4_v14_restore_snapshot.argtypes = [vp, vp]
        c.q4_v14_free_snapshot.argtypes = [vp]
        c.q4_v14_destroy.argtypes = [vp]

    def _load_tiers(self, hot_path: Optional[Path]) -> None:
        if hot_path and hot_path.exists():
            d = json.loads(hot_path.read_text())
            pairs = (d.get("hot_experts") or d.get("top_pairs") or d.get("pairs")) if isinstance(d, dict) else d
        else:
            pairs = [(l, e) for e in range(256) for l in range(40)]
        nv = min(self.tier_cfg.vram_slots, len(pairs))
        n5 = min(self.tier_cfg.ram_int5_slots, max(0, len(pairs) - nv))
        n4 = min(self.tier_cfg.ram_q4_slots, max(0, len(pairs) - nv - n5))
        vl = (ctypes.c_int * max(1, nv))(*[p[0] for p in pairs[:nv]])
        ve = (ctypes.c_int * max(1, nv))(*[p[1] for p in pairs[:nv]])
        r5l = (ctypes.c_int * max(1, n5))(*[p[0] for p in pairs[nv : nv + n5]])
        r5e = (ctypes.c_int * max(1, n5))(*[p[1] for p in pairs[nv : nv + n5]])
        r4l = (ctypes.c_int * max(1, n4))(*[p[0] for p in pairs[nv + n5 : nv + n5 + n4]])
        r4e = (ctypes.c_int * max(1, n4))(*[p[1] for p in pairs[nv + n5 : nv + n5 + n4]])
        self.lib.q4_v14_load_tiers(self.handle, vl, ve, nv, r5l, r5e, n5, r4l, r4e, n4)
        if self.ram_q2_slots > 0 or self.ram_q1_slots > 0 or self.q2_bin_path or self.q1_bin_path:
            self.lib.q4_v14_setup_lowbit_pools(
                self.handle, self.ram_q2_slots, self.ram_q1_slots,
                self.q2_bin_path.encode(), self.q1_bin_path.encode(),
            )
            off2 = nv + n5 + n4
            n2 = min(self.ram_q2_slots, max(0, len(pairs) - off2))
            off1 = off2 + n2
            n1 = min(self.ram_q1_slots, max(0, len(pairs) - off1))
            r2l = (ctypes.c_int * max(1, n2))(*[p[0] for p in pairs[off2 : off2 + n2]]) if n2 > 0 else (ctypes.c_int * 1)(0)
            r2e = (ctypes.c_int * max(1, n2))(*[p[1] for p in pairs[off2 : off2 + n2]]) if n2 > 0 else (ctypes.c_int * 1)(0)
            r1l = (ctypes.c_int * max(1, n1))(*[p[0] for p in pairs[off1 : off1 + n1]]) if n1 > 0 else (ctypes.c_int * 1)(0)
            r1e = (ctypes.c_int * max(1, n1))(*[p[1] for p in pairs[off1 : off1 + n1]]) if n1 > 0 else (ctypes.c_int * 1)(0)
            self.lib.q4_v14_load_lowbit_experts(self.handle, r2l, r2e, n2, r1l, r1e, n1)

    def set_nvme_quant_mode(self, mode: int) -> None:
        """0=auto INT5/Q4, 1=force Q4, 2=force Q2, 3=force Q1."""
        self.lib.q4_v14_set_nvme_quant_mode(self.handle, int(mode))

    def set_nvme_sim(self, bw_gbps: float = 0.0, lat_us: float = 0.0) -> None:
        self.lib.q4_v14_set_nvme_sim(self.handle, float(bw_gbps), float(lat_us))

    def set_tier_routing(
        self, enabled: bool = False, core_k: int = 4,
        bias_t2: float = 0.0, bias_t3: float = 0.0, margin_t2: float = 0.0, margin_t3: float = 0.0,
        drop_t3_w_thresh: float = 0.0, cold_q4_thresh: float = 0.0, force_plane_a: bool = False,
    ) -> None:
        self.lib.q4_v14_set_tier_routing(
            self.handle, int(enabled), int(core_k),
            float(bias_t2), float(bias_t3), float(margin_t2), float(margin_t3),
            float(drop_t3_w_thresh), float(cold_q4_thresh), int(force_plane_a),
        )

    def set_tier_routing_arrays(
        self, enabled: bool, core_k: int,
        bias_t2, bias_t3, margin_t2, margin_t3, drop_t3_w_thresh,
        cold_q4_thresh: float = 0.14, force_plane_a: bool = False,
    ) -> None:
        f40 = ctypes.c_float * 40
        self.lib.q4_v14_set_tier_routing_arrays(
            self.handle, int(enabled), int(core_k),
            f40(*bias_t2), f40(*bias_t3), f40(*margin_t2), f40(*margin_t3), f40(*drop_t3_w_thresh),
            float(cold_q4_thresh), int(force_plane_a),
        )

    def set_prefill_routing_arrays(
        self, enabled: bool, core_k: int,
        bias_t2, bias_t3, margin_t2, margin_t3, drop_t3_w_thresh,
        coalesce_margin, coalesce_bonus: float = 0.45,
        cold_q4_thresh: float = 0.22, force_plane_a: bool = True,
    ) -> None:
        f40 = ctypes.c_float * 40
        self.lib.q4_v14_set_prefill_routing_arrays(
            self.handle, int(enabled), int(core_k),
            f40(*bias_t2), f40(*bias_t3), f40(*margin_t2), f40(*margin_t3), f40(*drop_t3_w_thresh),
            f40(*coalesce_margin), float(coalesce_bonus),
            float(cold_q4_thresh), int(force_plane_a),
        )

    def clear_prefill_routing(self) -> None:
        self.lib.q4_v14_clear_prefill_routing(self.handle)

    def eval_prefill_decode_probe(
        self, tokens: List[int], n_prefill: int = 64, b_prefill: int = 4, disable_ple: bool = False
    ) -> Dict[str, float]:
        n = len(tokens)
        arr = (ctypes.c_int * n)(*[int(x) for x in tokens])
        out9 = (ctypes.c_double * 9)()
        self.lib.q4_v14_eval_prefill_decode_probe(
            self.handle, arr, n, int(n_prefill), int(b_prefill), int(disable_ple), out9
        )
        return {
            "prompt_nll": float(out9[0]),
            "prefill_tok_s": float(out9[1]),
            "cont_nll": float(out9[2]),
            "decode_tok_s": float(out9[3]),
            "batch_reuse": float(out9[4]),
            "unique_per_tok": float(out9[5]),
            "pf_nvme_pct": float(out9[6]),
            "dec_nvme_pct": float(out9[7]),
            "coalesces_per_tok": float(out9[8]),
        }

    def set_mep_prefetch(self, enabled: bool, k: int = 16, min_prob: float = 0.25, auto_miss_thresh: float = 0.025) -> None:
        self.lib.q4_v14_set_mep_prefetch(self.handle, int(enabled), int(k), float(min_prob), float(auto_miss_thresh))

    def reset(self) -> None:
        self.lib.q4_v14_reset(self.handle)

    def reset_stats(self) -> None:
        self.lib.q4_v14_reset_stats(self.handle)

    def pos(self) -> int:
        return int(self.lib.q4_v14_get_pos(self.handle))

    def step_token(self, tok: int, compute_logits: bool = True, disable_ple: bool = False) -> int:
        return int(self.lib.q4_v14_step_token(self.handle, int(tok), int(compute_logits), int(disable_ple)))

    def prefill_tokens(self, toks: List[int], compute_last_logits: bool = True, disable_ple: bool = False) -> int:
        """Fast B=4 batched prefill over toks."""
        n = len(toks)
        if n == 0:
            return -1
        # Prefill chunks of 4 without computing logits except on the very last chunk
        i = 0
        last_pick = -1
        picks = (ctypes.c_int * 4)()
        while i < n:
            b = min(4, n - i)
            is_last = (i + b == n)
            arr = (ctypes.c_int * b)(*[int(x) for x in toks[i : i + b]])
            if is_last and compute_last_logits:
                if b == 1:
                    last_pick = self.step_token(toks[i], compute_logits=True, disable_ple=disable_ple)
                else:
                    # Prefill first b-1 without logits, then last token with logits (saves 3*lm_head!)
                    arr_pre = (ctypes.c_int * (b - 1))(*[int(x) for x in toks[i : i + b - 1]])
                    self.lib.q4_v14_step_batch(self.handle, arr_pre, b - 1, 0, int(disable_ple), picks)
                    last_pick = self.step_token(toks[i + b - 1], compute_logits=True, disable_ple=disable_ple)
            else:
                self.lib.q4_v14_step_batch(self.handle, arr, b, 0, int(disable_ple), picks)
            i += b
        return last_pick

    def spec_step(self, x_tok: int, d_drafts: int = 2, disable_ple: bool = False) -> Tuple[List[int], int]:
        out_t = (ctypes.c_int * 4)()
        acc = ctypes.c_int(0)
        n_emit = int(self.lib.q4_v14_spec_step(self.handle, int(x_tok), int(d_drafts), int(disable_ple), out_t, ctypes.byref(acc)))
        return [int(out_t[i]) for i in range(n_emit)], int(acc.value)

    def copy_logits(self, slot: int = 0) -> np.ndarray:
        if slot == 0:
            self.lib.q4_v14_copy_logits(self.handle, ctypes.c_void_p(self._logits_buf.ctypes.data))
        else:
            self.lib.q4_v14_copy_logits_slot(self.handle, int(slot), ctypes.c_void_p(self._logits_buf.ctypes.data))
        return self._logits_buf

    def eval_nll_tokens(self, tokens: List[int], disable_ple: bool = False) -> Tuple[float, Dict[str, Any]]:
        self.reset()
        self.reset_stats()
        nll_sum = 0.0
        n_eval = len(tokens) - 1
        for i in range(n_eval):
            self.step_token(int(tokens[i]), compute_logits=True, disable_ple=disable_ple)
            lg = self.copy_logits()
            m = float(np.max(lg))
            lse = m + math.log(float(np.sum(np.exp(lg - m))))
            nll_sum += lse - float(lg[int(tokens[i + 1])])
        return nll_sum / max(1, n_eval), self.get_stats()

    def save_snapshot(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(self.lib.q4_v14_save_snapshot(self.handle))

    def restore_snapshot(self, snap: ctypes.c_void_p) -> None:
        self.lib.q4_v14_restore_snapshot(self.handle, snap)

    def free_snapshot(self, snap: ctypes.c_void_p) -> None:
        if snap and snap.value:
            self.lib.q4_v14_free_snapshot(snap)

    def get_stats(self) -> Dict[str, Any]:
        u64 = (ctypes.c_uint64 * 12)()
        f64 = (ctypes.c_double * 7)()
        es3 = (ctypes.c_uint64 * 3)()
        self.lib.q4_v14_get_stats(self.handle, u64, f64)
        self.lib.q4_v14_get_es_stats(self.handle, es3)
        tot_exp = max(1, int(u64[1] + u64[2] + u64[3] + u64[4] + u64[5]))
        t2_sw = int(u64[6])
        t3_sw = int(u64[7])
        t3_dr = int(u64[8])
        tot_routed = max(1, tot_exp + t3_dr)
        toks = int(u64[0])
        tot_ms = float(f64[4]) + float(f64[5])
        pf_uniq = int(es3[1])
        pf_asgn = int(es3[2])
        return {
            "tokens": toks,
            "gpu_hits": int(u64[1]),
            "ram_int5_hits": int(u64[2]),
            "ram_q4_hits": int(u64[3]),
            "nvme_misses": int(u64[4]),
            "pf_hits": int(u64[5]),
            "t2_swaps": t2_sw,
            "t3_swaps": t3_sw,
            "t3_drops": t3_dr,
            "t2_swap_pct": round(100.0 * t2_sw / tot_routed, 2),
            "t3_swap_pct": round(100.0 * t3_sw / tot_routed, 2),
            "t3_drop_pct": round(100.0 * t3_dr / tot_routed, 2),
            "total_swap_pct": round(100.0 * (t2_sw + t3_sw) / tot_routed, 2),
            "t2_swaps_per_tok": round(t2_sw / max(1, toks), 2),
            "t3_swaps_per_tok": round(t3_sw / max(1, toks), 2),
            "t3_drops_per_tok": round(t3_dr / max(1, toks), 2),
            "batch_coalesces": int(es3[0]),
            "prefill_batch_reuse": round(pf_asgn / pf_uniq, 2) if pf_uniq > 0 else 1.0,
            "mtp_steps": int(u64[9]),
            "mtp_proposed": int(u64[10]),
            "mtp_accepted": int(u64[11]),
            "mtp_accept_rate": (float(u64[11]) / max(1, int(u64[10]))) if int(u64[10]) > 0 else 0.0,
            "gpu_hit_pct": 100.0 * u64[1] / tot_exp,
            "ram_hit_pct": 100.0 * (u64[2] + u64[3]) / tot_exp,
            "nvme_miss_pct": 100.0 * (u64[4] + u64[5]) / tot_exp,
            "nvme_ms": float(f64[0]),
            "cpu_ms": float(f64[1]),
            "ple_ms": float(f64[2]),
            "mep_ms": float(f64[3]),
            "main_ms": float(f64[4]),
            "mtp_ms": float(f64[5]),
            "total_ms": tot_ms,
            "ssd_mb": float(f64[6]) / (1024.0 * 1024.0),
            "tok_s": (toks * 1000.0 / tot_ms) if tot_ms > 0 else 0.0,
        }

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.q4_v14_destroy(self.handle)
            self.handle = None
        self._keep.clear()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


class Qwen36V14Backend:
    """Adapter wrapping existing MaxMod5GBV14Engine (libmaxmod_5gb_v14.so) under the unified runtime."""

    def __init__(self, pack: MmpackInfo, tier_cfg: TierSelection, max_seq: int = 8192, enable_mtp: bool = True):
        t0 = time.perf_counter()
        from maxmod_v14_engine import MaxMod5GBV14Engine

        hot_p = pack.resolve("hot_profile")
        hot_pairs = None
        if hot_p and hot_p.exists():
            d = json.loads(hot_p.read_text())
            raw = (d.get("hot_experts") or d.get("top_pairs") or d.get("pairs")) if isinstance(d, dict) else d
            hot_pairs = [(int(l), int(e)) for l, e in raw]

        self.pack = pack
        self.tier_cfg = tier_cfg
        self.max_seq = max_seq
        self.eng = MaxMod5GBV14Engine(
            n_vram_slots=tier_cfg.vram_slots,
            max_ram_int5_slots=tier_cfg.ram_int5_slots,
            max_ram_q4_slots=tier_cfg.ram_q4_slots,
            mtp_vram_slots=tier_cfg.mtp_vram_slots,
            max_seq=max_seq,
            load_mtp=enable_mtp,
            hot_pairs=hot_pairs,
            sim_nvme_bw_gbps=tier_cfg.sim_nvme_bw_gbps,
            sim_nvme_lat_us=tier_cfg.sim_nvme_lat_us,
        )
        self.cfg = self.eng.cfg
        self.mtp_loaded = enable_mtp
        self.mep_loaded = False
        mep_p = pack.resolve("mep_sidecar")
        if mep_p and mep_p.exists():
            try:
                self.eng.load_mep_sidecar(str(mep_p))
                self.eng.set_mep_config(
                    enable_micro=1 if tier_cfg.enable_mep else 0,
                    prefetch_k=tier_cfg.mep_k,
                    min_prob=tier_cfg.mep_min_prob,
                )
                self.eng.set_mep_auto_thresh(tier_cfg.mep_auto_miss_thresh)
                self.mep_loaded = True
            except Exception:
                pass
        es = pack.load_es_profiles().get(tier_cfg.profile_name)
        if es:
            try:
                cqt = float(es.get("cold_q4_thresh", 0.14))
                self.eng.set_tier_policy_per_layer(
                    enabled=1 if es.get("enabled", True) else 0,
                    core_k=int(es.get("core_k", 4)),
                    bias_t2=np.array(es["bias_t2"], dtype=np.float32),
                    bias_t3=np.array(es["bias_t3"], dtype=np.float32),
                    margin_t2=np.array(es["margin_t2"], dtype=np.float32),
                    margin_t3=np.array(es["margin_t3"], dtype=np.float32),
                    drop_t3_w_thresh=np.array(es["drop_t3_w_thresh"], dtype=np.float32),
                    cold_q4_thresh=np.full(40, cqt, dtype=np.float32),
                )
            except Exception:
                pass
        self._pos = 0
        self._logits_buf = np.empty(self.cfg.vocab_size, dtype=np.float32)
        self.eng.lib.engine5g_step_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.eng.lib.engine5g_step_token.restype = ctypes.c_int
        self.eng.lib.engine5g_spec_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        self.eng.lib.engine5g_spec_step.restype = ctypes.c_int
        self.eng.lib.engine5g_copy_logits.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.load_time_s = time.perf_counter() - t0

    def reset(self) -> None:
        self.eng.reset()
        self._pos = 0

    def reset_stats(self) -> None:
        self.eng.reset_stats()

    def pos(self) -> int:
        return self._pos

    def step_token(self, tok: int, compute_logits: bool = True, disable_ple: bool = False) -> int:
        p = int(self.eng.lib.engine5g_step_token(self.eng.handle, int(tok), int(compute_logits)))
        self._pos += 1
        return p

    def prefill_tokens(self, toks: List[int], compute_last_logits: bool = True, disable_ple: bool = False) -> int:
        last_pick = -1
        for i, tk in enumerate(toks):
            is_last = (i == len(toks) - 1)
            last_pick = self.step_token(int(tk), compute_logits=(is_last and compute_last_logits))
        return last_pick

    def spec_step(self, x_tok: int, d_drafts: int = 2, disable_ple: bool = False) -> Tuple[List[int], int]:
        out_t = (ctypes.c_int * 4)()
        acc = ctypes.c_int(0)
        n_emit = int(self.eng.lib.engine5g_spec_step(self.eng.handle, int(x_tok), int(d_drafts), out_t, ctypes.byref(acc)))
        self._pos += n_emit
        return [int(out_t[i]) for i in range(n_emit)], int(acc.value)

    def copy_logits(self, slot: int = 0) -> np.ndarray:
        self.eng.lib.engine5g_copy_logits(self.eng.handle, ctypes.c_void_p(self._logits_buf.ctypes.data))
        return self._logits_buf

    def eval_nll_tokens(self, tokens: List[int], disable_ple: bool = False) -> Tuple[float, Dict[str, Any]]:
        self.reset()
        self.reset_stats()
        t0 = time.perf_counter()
        nll_sum = 0.0
        n_eval = len(tokens) - 1
        for i in range(n_eval):
            self.step_token(int(tokens[i]), compute_logits=True)
            lg = self.copy_logits()
            m = float(np.max(lg))
            lse = m + math.log(float(np.sum(np.exp(lg - m))))
            nll_sum += lse - float(lg[int(tokens[i + 1])])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        st = self.get_stats()
        st["tokens"] = n_eval
        st["total_ms"] = dt_ms
        st["tok_s"] = n_eval * 1000.0 / max(1e-6, dt_ms)
        return nll_sum / max(1, n_eval), st

    def save_snapshot(self):
        return None

    def restore_snapshot(self, snap) -> None:
        pass

    def free_snapshot(self, snap) -> None:
        pass

    def get_stats(self) -> Dict[str, Any]:
        s = self.eng.get_stats_v14() if hasattr(self.eng, "get_stats_v14") else {}
        tot_entries = int(s.get("total_entries", 0))
        toks = tot_entries // 320
        t2_sw = int(s.get("t2_swaps", 0))
        t3_sw = int(s.get("t3_swaps", 0))
        t3_dr = int(s.get("t3_drops", 0))
        tot_routed = max(1, tot_entries + t3_dr)
        return {
            "tokens": toks,
            "gpu_hit_pct": float(s.get("gpu_hit_pct", 0.0)),
            "ram_hit_pct": float(s.get("ram_hit_pct", 0.0)),
            "nvme_miss_pct": float(s.get("nvme_miss_pct", 0.0)),
            "t2_swaps": t2_sw,
            "t3_swaps": t3_sw,
            "t3_drops": t3_dr,
            "t2_swap_pct": round(100.0 * t2_sw / tot_routed, 2),
            "t3_swap_pct": round(100.0 * t3_sw / tot_routed, 2),
            "t3_drop_pct": round(100.0 * t3_dr / tot_routed, 2),
            "total_swap_pct": round(100.0 * (t2_sw + t3_sw) / tot_routed, 2),
            "t2_swaps_per_tok": round(t2_sw / max(1, toks), 2),
            "t3_swaps_per_tok": round(t3_sw / max(1, toks), 2),
            "t3_drops_per_tok": round(t3_dr / max(1, toks), 2),
            "pf_hits": int(s.get("pf_hits", 0)),
            "tok_s": float(s.get("tok_s", 0.0)),
            "ssd_mb": float(s.get("nvme_mib", 0.0)),
            "mtp_accept_rate": 0.0,
        }

    def close(self) -> None:
        if hasattr(self.eng, "close"):
            self.eng.close()
        if hasattr(self.eng, "_keepalive"):
            self.eng._keepalive.clear()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


@dataclass
class GenerationResult:
    prompt_tokens: int
    completion_tokens: int
    prefix_cache_hit_tokens: int
    prefill_tokens: int
    prefill_ms: float
    prefill_tok_s: float
    ttft_ms: float
    decode_ms: float
    decode_tok_s: float
    mtp_accepted: int
    mtp_proposed: int
    finish_reason: str
    text: str


class MaxModRuntime:
    """Thread-safe high-level serving runtime with tokenizer, prefix cache, MTP-2, and telemetry."""

    def __init__(
        self,
        model_ref: str | Path,
        profile: str = "auto",
        max_seq: int = 8192,
        enable_mtp: bool = True,
        mtp_drafts: int = 2,
        mtp_temp_threshold: float = 0.25,
        enable_online_es: bool = True,
        start_online_es_bg: bool = False,
    ):
        self.pack = load_mmpack(model_ref)
        exp_path = self.pack.resolve("experts_prog")
        self.hw: HardwareProfile = probe_hardware(str(exp_path) if exp_path else "", ssd_bench_ms=200)
        self.tier_cfg: TierSelection = select_tier_config(self.hw, self.pack.arch, profile=profile)
        self.max_seq = max_seq
        self.enable_mtp = enable_mtp
        self.mtp_drafts = mtp_drafts
        self.mtp_temp_threshold = mtp_temp_threshold
        self._lock = threading.Lock()

        tok_dir = self.pack.resolve("tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
        self.eos_ids = {int(self.pack.manifest.get("eos_token_id", 248044))}
        for cand in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(cand)
            if isinstance(tid, int) and tid >= 0:
                self.eos_ids.add(tid)

        if self.pack.arch == "qwen4_moe_ple":
            self.backend = Qwen4MtpBackend(self.pack, self.tier_cfg, max_seq=max_seq, enable_mtp=enable_mtp)
        else:
            self.backend = Qwen36V14Backend(self.pack, self.tier_cfg, max_seq=max_seq, enable_mtp=enable_mtp)

        # Prefix cache: live sequence + up to 2 saved snapshots (system+tools & previous turn)
        self._live_tokens: List[int] = []
        self._snapshots: List[Tuple[List[int], Any]] = []  # [(tokens, opaque_ptr)]
        self._max_snapshots = 2

        # Cumulative server telemetry for HUD / /metrics
        self.metrics: Dict[str, Any] = {
            "requests_total": 0,
            "prompt_tokens_total": 0,
            "prefill_tokens_total": 0,
            "prefill_ms_total": 0.0,
            "completion_tokens_total": 0,
            "prefix_cache_hits": 0,
            "prefix_tokens_reused": 0,
            "last_prefill_tokens": 0,
            "last_prefill_ms": 0.0,
            "last_prefill_tok_s": 0.0,
            "avg_prefill_tok_s": 0.0,
            "last_ttft_ms": 0.0,
            "last_decode_tok_s": 0.0,
            "last_mtp_accept_rate": 0.0,
            "active_request": False,
        }

        # Online Session-Adaptive Dual-Phase ES Router Optimizer (Qwen4 backend)
        self.online_es = None
        if enable_online_es and hasattr(self.backend, "eval_prefill_decode_probe"):
            from maxmod_pkg.online_es import OnlineRouterES, RouterGenome

            es_dict = self.pack.load_es_profiles().get(self.tier_cfg.profile_name, {})
            init_genome = RouterGenome.from_static_profile(es_dict, profile_name=self.tier_cfg.profile_name)
            persist_p = self.pack.pack_dir / f"session_es_{self.tier_cfg.profile_name.lower()}.json"
            self.online_es = OnlineRouterES(
                backend=self.backend,
                lock=self._lock,
                initial_genome=init_genome,
                persist_path=persist_p,
                is_busy_fn=lambda: bool(self.metrics.get("active_request", False)),
            )
            if start_online_es_bg:
                self.online_es.start_background()

    def format_chat_prompt(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Tuple[str, bool]:
        """Render OpenAI messages + tools using the model's exact Jinja chat template."""
        norm_msgs: List[Dict[str, Any]] = []
        for m in messages:
            msg = dict(m)
            # Ensure tool_calls arguments are dicts for Qwen4/Qwen3.6 Jinja templates
            if msg.get("tool_calls"):
                fixed_calls = []
                for tc in msg["tool_calls"]:
                    tc2 = dict(tc)
                    fn = dict(tc2.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            fn["arguments"] = json.loads(args) if args.strip() else {}
                        except Exception:
                            fn["arguments"] = {"raw": args}
                    tc2["function"] = fn
                    fixed_calls.append(tc2)
                msg["tool_calls"] = fixed_calls
            if msg.get("content") is None:
                msg["content"] = ""
            norm_msgs.append(msg)

        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        if self.pack.arch == "qwen4_moe_ple":
            if enable_thinking is not None:
                kwargs["enable_thinking"] = bool(enable_thinking)
            elif reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort
            else:
                # Default to low reasoning effort for responsive interactive agentic tool use unless overridden
                kwargs["reasoning_effort"] = "low"
        else:
            if enable_thinking is not None:
                kwargs["enable_thinking"] = bool(enable_thinking)

        try:
            prompt = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        except Exception:
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("enable_thinking", None)
            prompt = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)

        started_in_think = prompt.rstrip().endswith("<think>")
        return prompt, started_in_think

    def _prepare_prefix(self, prompt_ids: List[int]) -> Tuple[int, int]:
        """Reuse live state or saved prefix snapshot; prefill only the new suffix.
        Returns (prefix_reused_len, first_greedy_token)."""
        # 1. Exact prefix match against live state (strict extension)
        reused = 0
        if self._live_tokens and len(prompt_ids) > len(self._live_tokens):
            if prompt_ids[: len(self._live_tokens)] == self._live_tokens:
                reused = len(self._live_tokens)

        # 2. Check saved snapshots for longest strict prefix match
        if reused == 0 and self._snapshots:
            best_idx = -1
            best_len = 0
            for idx, (stoks, _ptr) in enumerate(self._snapshots):
                if len(stoks) < len(prompt_ids) and len(stoks) > best_len and prompt_ids[: len(stoks)] == stoks:
                    best_len = len(stoks)
                    best_idx = idx
            if best_idx >= 0:
                self.backend.restore_snapshot(self._snapshots[best_idx][1])
                self._live_tokens = list(self._snapshots[best_idx][0])
                reused = best_len

        if reused == 0:
            self.backend.reset()
            self._live_tokens = []
        else:
            self.metrics["prefix_cache_hits"] += 1
            self.metrics["prefix_tokens_reused"] += reused

        suffix = prompt_ids[reused:]
        t_pf0 = time.perf_counter()
        first_greedy = self.backend.prefill_tokens(suffix, compute_last_logits=True)
        pf_ms = (time.perf_counter() - t_pf0) * 1000.0
        n_pf = len(suffix)
        pf_tok_s = (n_pf * 1000.0 / pf_ms) if (pf_ms > 0.0 and n_pf > 0) else 0.0
        self.metrics["prefill_tokens_total"] += n_pf
        self.metrics["prefill_ms_total"] += pf_ms
        self.metrics["last_prefill_tokens"] = n_pf
        self.metrics["last_prefill_ms"] = round(pf_ms, 2)
        self.metrics["last_prefill_tok_s"] = round(pf_tok_s, 2)
        if self.metrics["prefill_ms_total"] > 0:
            self.metrics["avg_prefill_tok_s"] = round(
                self.metrics["prefill_tokens_total"] * 1000.0 / self.metrics["prefill_ms_total"], 2
            )
        self._live_tokens = list(prompt_ids)

        # Save snapshot of prompt prefix (especially valuable when system+tools prompt is >64 tokens!)
        if len(prompt_ids) >= 64 and len(prompt_ids) < self.max_seq - 256:
            # Avoid duplicate snapshots of same token list
            if not any(s[0] == prompt_ids for s in self._snapshots):
                snap = self.backend.save_snapshot()
                if snap is not None:
                    self._snapshots.append((list(prompt_ids), snap))
                    if len(self._snapshots) > self._max_snapshots:
                        _, old_ptr = self._snapshots.pop(0)
                        self.backend.free_snapshot(old_ptr)

        return reused, first_greedy, n_pf, pf_ms, pf_tok_s

    def generate_stream(
        self,
        prompt_ids: List[int],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 40,
        repetition_penalty: float = 1.0,
        stop: Optional[List[str]] = None,
        use_mtp: Optional[bool] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yields incremental token events {'piece': str, 'token_id': int} and final {'done': True, 'result': GenerationResult}."""
        with self._lock:
            self.metrics["active_request"] = True
            self.metrics["requests_total"] += 1
            try:
                if len(prompt_ids) >= self.max_seq - 16:
                    prompt_ids = prompt_ids[-(self.max_seq - max(64, min(512, max_tokens))) :]

                t_start = time.perf_counter()
                if self.online_es is not None:
                    self.online_es.observe_prompt(prompt_ids)
                reused, first_greedy, n_pf, pf_ms, pf_tok_s = self._prepare_prefix(prompt_ids)

                # First generated token
                if temperature <= self.mtp_temp_threshold and repetition_penalty == 1.0:
                    cur_tok = first_greedy
                else:
                    lg = self.backend.copy_logits()
                    cur_tok = sample_next_token(lg, temperature, top_p, top_k, repetition_penalty, [])

                ttft_ms = (time.perf_counter() - t_start) * 1000.0
                self.metrics["last_ttft_ms"] = round(ttft_ms, 2)
                t_dec0 = time.perf_counter()

                gen_ids: List[int] = []
                decoded_so_far = ""
                finish_reason = "length"
                mtp_acc_tot = 0
                mtp_prop_tot = 0

                do_mtp = (
                    (use_mtp if use_mtp is not None else self.enable_mtp)
                    and self.backend.mtp_loaded
                    and self.mtp_drafts > 0
                    and temperature <= self.mtp_temp_threshold
                    and repetition_penalty == 1.0
                )

                stop_seqs = [s for s in (stop or []) if s]

                def _emit_token(tid: int) -> Optional[str]:
                    nonlocal decoded_so_far, finish_reason
                    if tid in self.eos_ids:
                        finish_reason = "stop"
                        return None
                    gen_ids.append(tid)
                    full = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                    piece = full[len(decoded_so_far) :]
                    decoded_so_far = full
                    for ss in stop_seqs:
                        if ss in decoded_so_far:
                            finish_reason = "stop"
                            # Trim stop sequence from piece
                            cut = decoded_so_far.find(ss)
                            piece = decoded_so_far[len(decoded_so_far) - len(piece) : cut]
                            decoded_so_far = decoded_so_far[:cut]
                            return piece
                    return piece

                # Emit first token
                if max_tokens > 0:
                    p0 = _emit_token(cur_tok)
                    if p0 is None:
                        finish_reason = "stop"
                    else:
                        if p0:
                            yield {"piece": p0, "token_id": cur_tok}
                        if finish_reason == "stop":
                            pass
                        else:
                            # Main decode loop
                            while len(gen_ids) < max_tokens and self.backend.pos() < self.max_seq - 4:
                                if do_mtp and (max_tokens - len(gen_ids)) >= 2:
                                    d_try = min(self.mtp_drafts, max_tokens - len(gen_ids), self.max_seq - 4 - self.backend.pos())
                                    emitted, acc = self.backend.spec_step(cur_tok, d_drafts=d_try)
                                    self._live_tokens.append(cur_tok)
                                    for i_e in range(len(emitted) - 1):
                                        self._live_tokens.append(emitted[i_e])
                                    mtp_prop_tot += d_try
                                    mtp_acc_tot += acc

                                    stopped = False
                                    for tk in emitted:
                                        piece = _emit_token(tk)
                                        if piece is None:
                                            stopped = True
                                            break
                                        if piece:
                                            yield {"piece": piece, "token_id": tk}
                                        if finish_reason == "stop" or len(gen_ids) >= max_tokens:
                                            stopped = True
                                            break
                                    if stopped:
                                        break
                                    cur_tok = emitted[-1]
                                else:
                                    nxt_greedy = self.backend.step_token(cur_tok, compute_logits=True)
                                    self._live_tokens.append(cur_tok)
                                    if temperature <= 1e-4 and repetition_penalty == 1.0:
                                        nxt = nxt_greedy
                                    else:
                                        lg = self.backend.copy_logits()
                                        nxt = sample_next_token(lg, temperature, top_p, top_k, repetition_penalty, gen_ids)
                                    piece = _emit_token(nxt)
                                    if piece is None:
                                        break
                                    if piece:
                                        yield {"piece": piece, "token_id": nxt}
                                    if finish_reason == "stop":
                                        break
                                    cur_tok = nxt

                dec_ms = (time.perf_counter() - t_dec0) * 1000.0
                n_comp = len(gen_ids)
                dec_tok_s = (max(0, n_comp - 1) * 1000.0 / dec_ms) if (dec_ms > 0 and n_comp > 1) else (n_comp * 1000.0 / max(1.0, ttft_ms + dec_ms))

                self.metrics["prompt_tokens_total"] += len(prompt_ids)
                self.metrics["completion_tokens_total"] += n_comp
                self.metrics["last_ttft_ms"] = round(ttft_ms, 2)
                self.metrics["last_decode_tok_s"] = round(dec_tok_s, 2)
                if mtp_prop_tot > 0:
                    self.metrics["last_mtp_accept_rate"] = round(mtp_acc_tot / mtp_prop_tot, 4)

                yield {
                    "done": True,
                    "result": GenerationResult(
                        prompt_tokens=len(prompt_ids),
                        completion_tokens=n_comp,
                        prefix_cache_hit_tokens=reused,
                        prefill_tokens=n_pf,
                        prefill_ms=round(pf_ms, 2),
                        prefill_tok_s=round(pf_tok_s, 2),
                        ttft_ms=round(ttft_ms, 2),
                        decode_ms=round(dec_ms, 2),
                        decode_tok_s=round(dec_tok_s, 2),
                        mtp_accepted=mtp_acc_tot,
                        mtp_proposed=mtp_prop_tot,
                        finish_reason=finish_reason,
                        text=decoded_so_far,
                    ),
                }
            finally:
                self.metrics["active_request"] = False

    def telemetry_snapshot(self) -> Dict[str, Any]:
        st = self.backend.get_stats()
        return {
            "model_id": self.pack.model_id,
            "arch": self.pack.arch,
            "profile": self.tier_cfg.profile_name,
            "device": self.hw.device_name,
            "mtp_enabled": bool(self.enable_mtp and self.backend.mtp_loaded),
            "mep_enabled": bool(self.tier_cfg.enable_mep and self.backend.mep_loaded),
            "vram_used_gib": round(get_gpu_used_gib(), 2),
            "rss_gib": round(get_proc_rss_gib(), 2),
            "kv_pos": self.backend.pos(),
            "max_seq": self.max_seq,
            "prefix_snapshots": len(self._snapshots),
            "engine": st,
            "server": dict(self.metrics),
            "online_es": self.online_es.snapshot() if self.online_es is not None else {"enabled": False},
        }

    def close(self) -> None:
        if self.online_es is not None:
            self.online_es.stop_background()
        for _, ptr in self._snapshots:
            self.backend.free_snapshot(ptr)
        self._snapshots.clear()
        self.backend.close()
