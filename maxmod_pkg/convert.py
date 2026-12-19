"""
MaxMod Model Converter & .mmpack Packager (`maxmod convert <hf_dir>`)
=====================================================================
Converts HuggingFace Qwen4-35B-A3B or Qwen3.6-35B-A3B checkpoints into a
single self-contained hardware-neutral `.mmpack/` bundle:
  - manifest.json            (architecture metadata, file map, PLE metadata)
  - core.pt                  (resident dense INT8 core + lm_head)
  - core_lean.pt             (optional INT5 dense core + 32K shortlist lm_head)
  - embed_tokens_bf16.bin    (BF16 token embedding table)
  - experts_int5_prog.bin    (2-Plane Progressive INT5: Plane-A Q4 + Plane-B lo1)
  - mtp_int4_g32.pt          (native MTP-2 draft layer: INT8 dense + INT4-g32 experts)
  - ple_int8_part0/1.bin     (Qwen4 20.5B Dual-NVMe N-gram PLE table)
  - mep_sidecar_fp16.bin     (32 MiB FP16 MEP sidecar predictor)
  - hot_profile.json         (10,240 experts sorted by empirical activation frequency)
  - es_profiles.json         (validated Phase 3 ES per-layer routing policies)
  - tokenizer/               (tokenizer.json, tokenizer_config.json, chat_template.jinja)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, "/home/ruti/dev/maxmod")
from export_5gb_qwen36 import (
    INT4_EXPERT_BYTES,
    INT5_EXPERT_BYTES,
    quantize_int4_g32_matrix,
    quantize_int8_row,
)


def _link_or_copy(src: Path, dst: Path, mode: str = "symlink") -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError:
            os.symlink(src.resolve(), dst)
    else:
        os.symlink(src.resolve(), dst)


def export_qwen4_mtp_int4(hf_dir: Path, out_pt: Path, short_lm_vocab: int = 32768) -> Path:
    """Export Qwen4-35B-A3B's native 31-key MTP head to INT8 dense + INT4-g32 experts (~480 MiB)."""
    if out_pt.exists() and out_pt.stat().st_size > 400_000_000:
        print(f"[convert] Qwen4 MTP already exists at {out_pt} ({out_pt.stat().st_size / (1<<20):.1f} MiB), skipping.", flush=True)
        return out_pt

    t0 = time.perf_counter()
    print(f"[convert] Exporting Qwen4 native 31-key MTP head from {hf_dir} -> {out_pt}...", flush=True)
    idx = json.load(open(hf_dir / "model.safetensors.index.json"))["weight_map"]

    def load_t(key: str) -> torch.Tensor:
        with safe_open(str(hf_dir / idx[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    mtp_state: Dict[str, object] = {}

    bf16_keys = [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.shared_expert_gate.weight",
    ]
    for k in bf16_keys:
        mtp_state[k] = load_t(k).to(torch.bfloat16).contiguous()

    int8_keys = [
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    ]
    for k in int8_keys:
        mtp_state[k] = quantize_int8_row(load_t(k))

    # Quantize all 256 MTP experts -> SoA INT4-g32 (1,769,472 B/expert = 432 MiB total)
    gu = load_t("mtp.layers.0.mlp.experts.gate_up_proj").float().numpy()  # [256, 1024, 2048]
    dn = load_t("mtp.layers.0.mlp.experts.down_proj").float().numpy()     # [256, 2048, 512]
    exp_arr = np.empty((256, INT4_EXPERT_BYTES), dtype=np.uint8)

    def _quant_e(e: int) -> None:
        b_gu = quantize_int4_g32_matrix(gu[e])
        b_dn = quantize_int4_g32_matrix(dn[e])
        exp_arr[e, : len(b_gu)] = np.frombuffer(b_gu, dtype=np.uint8)
        exp_arr[e, len(b_gu) :] = np.frombuffer(b_dn, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(_quant_e, range(256)))
    del gu, dn

    mtp_state["experts_int4_g32"] = torch.from_numpy(exp_arr)

    # Also build a 32K frequent-token shortlist draft lm_head (tokens 0..32767 = BPE core ASCII/code/English!)
    # This trims MTP lm_head from 508 MiB (1.41 ms) -> 64 MiB (0.18 ms)!
    lm_key = "lm_head.weight"
    if lm_key in idx and short_lm_vocab > 0:
        lm_w = load_t(lm_key)
        V = lm_w.shape[0]
        sv = min(short_lm_vocab, V)
        # BPE merges 0..sv-1 cover >98.5% of code + English + JSON/XML tool tokens; include EOS/im_end specials too
        ids = torch.arange(sv, dtype=torch.int32)
        specials = [248044, 248045, 248046, 248068, 248069]
        valid_sp = [s for s in specials if s < V]
        if valid_sp:
            ids[-len(valid_sp) :] = torch.tensor(valid_sp, dtype=torch.int32)
        sub_q, sub_s = quantize_int8_row(lm_w[ids.long()])
        mtp_state["lm_head_short32k"] = (sub_q, sub_s, ids)
        del lm_w

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mtp_state, out_pt)
    print(f"[convert] Saved Qwen4 MTP INT4-g32 ({out_pt.stat().st_size / (1<<20):.1f} MiB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_pt


def _build_default_es_profiles(arch: str) -> Dict[str, dict]:
    """Build validated Phase 3 ES per-layer routing policies for P1, P2, and P3."""
    if arch == "qwen4_moe_ple":
        # Load calibrated Qwen4 profiles matching Table 2.1, 2.2, 2.3
        p1 = {
            "enabled": True, "core_k": 4, "cold_q4_thresh": 0.14, "force_plane_a": False,
            "bias_t2": [0.25] * 40, "bias_t3": [0.55] * 40,
            "margin_t2": [0.20] * 40, "margin_t3": [0.45] * 40,
            "drop_t3_w_thresh": [0.03] * 40,
        }
        g_m2 = [0.16, 0.22, 0.24, 0.20]
        g_m3 = [0.42, 0.56, 0.60, 0.52]
        g_dr = [0.025, 0.040, 0.045, 0.035]
        p2 = {
            "enabled": True, "core_k": 4, "cold_q4_thresh": 0.16, "force_plane_a": True,
            "bias_t2": [0.25] * 40, "bias_t3": [0.65] * 40,
            "margin_t2": [g_m2[l // 10] for l in range(40)],
            "margin_t3": [g_m3[l // 10] for l in range(40)],
            "drop_t3_w_thresh": [g_dr[l // 10] for l in range(40)],
        }
        p3 = {
            "enabled": True, "core_k": 4, "cold_q4_thresh": 0.18, "force_plane_a": True,
            "bias_t2": [0.0] * 40, "bias_t3": [0.65] * 40,
            "margin_t2": [0.0] * 40, "margin_t3": [0.55] * 40,
            "drop_t3_w_thresh": [0.045] * 40,
        }
        return {"P1_Desktop_12G": p1, "P2_MacMini_M4_16G": p2, "P3_ZeroDDR4_NVMe": p3}

    # Qwen3.6-35B-A3B: pull saved Phase 3 ES arrays if available
    es_path = Path("/home/ruti/dev/maxmod/results/v14_phase3_es_policies.json")
    p1 = {
        "enabled": True, "core_k": 4, "cold_q4_thresh": 0.14, "force_plane_a": False,
        "bias_t2": [0.22] * 40, "bias_t3": [0.50] * 40,
        "margin_t2": [0.18] * 40, "margin_t3": [0.42] * 40,
        "drop_t3_w_thresh": [0.025] * 40,
    }
    p2 = {
        "enabled": True, "core_k": 4, "cold_q4_thresh": 0.16, "force_plane_a": True,
        "bias_t2": [0.24] * 40, "bias_t3": [0.60] * 40,
        "margin_t2": [0.20] * 40, "margin_t3": [0.50] * 40,
        "drop_t3_w_thresh": [0.035] * 40,
    }
    p3 = {
        "enabled": True, "core_k": 4, "cold_q4_thresh": 0.18, "force_plane_a": True,
        "bias_t2": [0.0] * 40, "bias_t3": [0.65] * 40,
        "margin_t2": [0.0] * 40, "margin_t3": [0.55] * 40,
        "drop_t3_w_thresh": [0.04] * 40,
    }
    if es_path.exists():
        saved = json.loads(es_path.read_text())
        if "P1_Desktop_12G" in saved:
            s1 = saved["P1_Desktop_12G"]
            if isinstance(s1.get("best_margin_t2"), list) and len(s1["best_margin_t2"]) == 40:
                p1["margin_t2"] = s1["best_margin_t2"]
            if isinstance(s1.get("best_margin_t3"), list) and len(s1["best_margin_t3"]) == 40:
                p1["margin_t3"] = s1["best_margin_t3"]
            if s1.get("best_cold_q4_thresh") is not None:
                cqt = s1["best_cold_q4_thresh"]
                p1["cold_q4_thresh"] = float(np.mean(cqt)) if isinstance(cqt, list) else float(cqt)
        if "P2_MacMini_M4_16G" in saved:
            s2 = saved["P2_MacMini_M4_16G"]
            if isinstance(s2.get("best_margin_t3"), list) and len(s2["best_margin_t3"]) == 40:
                p2["margin_t3"] = s2["best_margin_t3"]
            if isinstance(s2.get("best_drop_t3"), list) and len(s2["best_drop_t3"]) == 40:
                p2["drop_t3_w_thresh"] = s2["best_drop_t3"]
    return {"P1_Desktop_12G": p1, "P2_MacMini_M4_16G": p2, "P3_ZeroDDR4_NVMe": p3}


def _copy_tokenizer(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Prefer tokenizer-compat for Qwen4 so standard HF AutoTokenizer loads cleanly everywhere
    tok_src = (src_dir / "tokenizer-compat") if (src_dir / "tokenizer-compat").exists() else src_dir
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "generation_config.json", "special_tokens_map.json"):
        f = tok_src / name
        if not f.exists():
            f = src_dir / name
        if f.exists():
            shutil.copy2(f, dst_dir / name)


def convert_hf_to_mmpack(
    hf_dir: Path,
    out_dir: Path,
    link_mode: str = "symlink",
    export_mtp: bool = True,
) -> Path:
    """Convert a Qwen4-35B-A3B or Qwen3.6-35B-A3B HF directory into a unified .mmpack bundle."""
    hf_dir = Path(hf_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_raw = json.loads((hf_dir / "config.json").read_text())
    tcfg = cfg_raw.get("text_config", cfg_raw)
    model_type = str(cfg_raw.get("model_type", tcfg.get("model_type", ""))).lower()
    is_qwen4 = "qwen4" in model_type or "qwen4" in hf_dir.name.lower()
    arch = "qwen4_moe_ple" if is_qwen4 else "qwen36_moe"
    model_id = "qwen4-35b-a3b" if is_qwen4 else "qwen3.6-35b-a3b"

    print(f"[convert] Packaging {model_id} (arch={arch}) -> {out_dir} (link_mode={link_mode})", flush=True)
    _copy_tokenizer(hf_dir, out_dir / "tokenizer")

    files_map: Dict[str, Optional[str]] = {
        "core": "core.pt",
        "core_lean": None,
        "embed": "embed_tokens_bf16.bin",
        "experts_prog": "experts_int5_prog.bin",
        "mtp": "mtp_int4_g32.pt" if export_mtp else None,
        "mep_sidecar": "mep_sidecar_fp16.bin",
        "hot_profile": "hot_profile.json",
        "es_profiles": "es_profiles.json",
        "tokenizer": "tokenizer",
    }
    ple_block: Dict[str, object] = {"enabled": False}

    if is_qwen4:
        core_src = Path("/home/ruti/dev/maxmod/nvme_qwen4/core_qwen4_k3.pt")
        embed_src = Path("/home/ruti/dev/maxmod/nvme_qwen4/embed_tokens_bf16.bin")
        exp_src = Path("/nvme2/qwen4_experts_int5_prog.bin")
        ple0_src = Path("/home/ruti/dev/maxmod/nvme_qwen4/ple_int8_part0.bin")
        ple1_src = Path("/nvme2/qwen4_ple_int8_part1.bin")
        mep_src = Path("/nvme2/mep_traces_qwen4/qwen4_mep_sidecar_fp16.bin")
        hot_src = Path("/nvme2/mep_traces_qwen4/qwen4_m50b_hot_profile_10240.json")

        # If progressive INT5 experts don't exist yet, run export_5gb_qwen4
        if not exp_src.exists():
            import export_5gb_qwen4
            export_5gb_qwen4.main()

        _link_or_copy(core_src, out_dir / "core.pt", link_mode)
        _link_or_copy(embed_src, out_dir / "embed_tokens_bf16.bin", link_mode)
        _link_or_copy(exp_src, out_dir / "experts_int5_prog.bin", link_mode)
        _link_or_copy(ple0_src, out_dir / "ple_int8_part0.bin", link_mode)
        _link_or_copy(ple1_src, out_dir / "ple_int8_part1.bin", link_mode)
        if mep_src.exists():
            _link_or_copy(mep_src, out_dir / "mep_sidecar_fp16.bin", link_mode)
        else:
            files_map["mep_sidecar"] = None
        if hot_src.exists():
            shutil.copy2(hot_src, out_dir / "hot_profile.json")
        else:
            files_map["hot_profile"] = None

        if export_mtp:
            export_qwen4_mtp_int4(hf_dir, out_dir / "mtp_int4_g32.pt")

        # Extract PLE metadata from core.pt
        core_meta = torch.load(core_src, map_location="cpu", weights_only=False)["ple_meta"]
        ple_block = {
            "enabled": True,
            "part0": "ple_int8_part0.bin",
            "part1": "ple_int8_part1.bin",
            "rows_per_shard": int(core_meta["rows_per_shard"]),
            "eos_token_id": int(core_meta["eos_token_id"]),
            "layer_multipliers": [int(x) for x in core_meta["layer_multipliers"]],
            "ngram_heads_offsets": [int(x) for x in core_meta["ngram_heads_offsets"]],
            "ngram_heads_vocab_sizes": [int(x) for x in core_meta["ngram_heads_vocab_sizes"]],
        }
    else:
        core_src = Path("/home/ruti/dev/maxmod/nvme_model/core_ldlq_m50b_k3.pt")
        lean_src = Path("/media/ruti/Expansion/models/maxmod_5gb/core_lean_int5.pt")
        embed_src = Path("/home/ruti/dev/maxmod/nvme_model/embed_tokens_bf16.bin")
        exp_src = Path("/nvme2/experts_int5_prog.bin")
        mtp_src = Path("/media/ruti/Expansion/models/maxmod_5gb/mtp_int4_g32.pt")
        mep_src = Path("/nvme2/mep_traces/mep_sidecar_fp16.bin")
        hot_src = Path("/nvme2/mep_traces/m50b_hot_profile_10240.json")

        _link_or_copy(core_src, out_dir / "core.pt", link_mode)
        if lean_src.exists():
            _link_or_copy(lean_src, out_dir / "core_lean.pt", link_mode)
            files_map["core_lean"] = "core_lean.pt"
        _link_or_copy(embed_src, out_dir / "embed_tokens_bf16.bin", link_mode)
        _link_or_copy(exp_src, out_dir / "experts_int5_prog.bin", link_mode)
        if export_mtp and mtp_src.exists():
            _link_or_copy(mtp_src, out_dir / "mtp_int4_g32.pt", link_mode)
        else:
            files_map["mtp"] = None
        if mep_src.exists():
            _link_or_copy(mep_src, out_dir / "mep_sidecar_fp16.bin", link_mode)
        else:
            files_map["mep_sidecar"] = None
        if hot_src.exists():
            shutil.copy2(hot_src, out_dir / "hot_profile.json")
        else:
            files_map["hot_profile"] = None

    es_profiles = _build_default_es_profiles(arch)
    (out_dir / "es_profiles.json").write_text(json.dumps(es_profiles, indent=2))

    manifest = {
        "format_version": 1,
        "model_id": model_id,
        "arch": arch,
        "source_hf_dir": str(hf_dir),
        "quantization": {
            "experts": "prog_int5_g32 (Plane-A BlockQ4 + Plane-B lo1)",
            "dense_core": "int8_per_row" if is_qwen4 else "hybrid_int5_g32_int8",
            "mtp": "int4_g32_hybrid" if files_map["mtp"] else "none",
            "ple": "dual_nvme_int8_130b" if is_qwen4 else "none",
        },
        "num_layers": int(tcfg.get("num_hidden_layers", 40)),
        "hidden_size": int(tcfg.get("hidden_size", 2048)),
        "vocab_size": int(tcfg.get("vocab_size", 248320)),
        "num_experts": int(tcfg.get("num_experts", 256)),
        "num_experts_per_tok": int(tcfg.get("num_experts_per_tok", 8)),
        "moe_intermediate_size": int(tcfg.get("moe_intermediate_size", 512)),
        "full_attention_interval": int(tcfg.get("full_attention_interval", 4)),
        "rms_norm_eps": float(tcfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(tcfg.get("rope_theta", tcfg.get("rope_parameters", {}).get("rope_theta", 10000000.0))),
        "partial_rotary_factor": float(tcfg.get("partial_rotary_factor", 0.25)),
        "max_position_embeddings": int(tcfg.get("max_position_embeddings", 262144)),
        "eos_token_id": int(tcfg.get("eos_token_id", 248044)),
        "files": files_map,
        "ple": ple_block,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[convert] Wrote manifest: {out_dir / 'manifest.json'}", flush=True)
    return out_dir
