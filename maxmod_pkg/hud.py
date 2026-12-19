"""Live Terminal Telemetry HUD for MaxMod-Serve (`maxmod hud`)."""

from __future__ import annotations

import json
import sys
import time
import urllib.request


def _bar(pct: float, width: int = 20) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(width * pct / 100.0))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {pct:5.1f}%"


def run_hud(url: str = "http://127.0.0.1:8080/metrics", interval: float = 0.5, once: bool = False) -> None:
    prev_ssd_mb = None
    prev_t2 = None
    prev_t3 = None
    prev_dr = None
    prev_t = None

    while True:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            if once:
                print(f"[maxmod hud] Unable to reach {url}: {e}")
                return
            sys.stdout.write(f"\033[2J\033[HMaxMod-Serve Telemetry HUD  (waiting for {url}: {e})\n")
            sys.stdout.flush()
            time.sleep(interval)
            continue

        now = time.perf_counter()
        eng = data.get("engine", {})
        srv = data.get("server", {})
        ssd_mb = float(eng.get("ssd_mb", 0.0))
        t2_cnt = int(eng.get("t2_swaps", 0))
        t3_cnt = int(eng.get("t3_swaps", 0))
        dr_cnt = int(eng.get("t3_drops", 0))

        ssd_mb_s = 0.0
        t2_rate_s = 0.0
        t3_rate_s = 0.0
        dr_rate_s = 0.0
        if prev_t is not None and now > prev_t:
            dt = now - prev_t
            if prev_ssd_mb is not None:
                ssd_mb_s = max(0.0, (ssd_mb - prev_ssd_mb) / dt)
            if prev_t2 is not None:
                t2_rate_s = max(0.0, (t2_cnt - prev_t2) / dt)
            if prev_t3 is not None:
                t3_rate_s = max(0.0, (t3_cnt - prev_t3) / dt)
            if prev_dr is not None:
                dr_rate_s = max(0.0, (dr_cnt - prev_dr) / dt)

        prev_ssd_mb, prev_t2, prev_t3, prev_dr, prev_t = ssd_mb, t2_cnt, t3_cnt, dr_cnt, now

        t2_pct = float(eng.get("t2_swap_pct", 0.0))
        t3_pct = float(eng.get("t3_swap_pct", 0.0))
        dr_pct = float(eng.get("t3_drop_pct", 0.0))
        tot_sw_pct = float(eng.get("total_swap_pct", t2_pct + t3_pct))
        t2_pt = float(eng.get("t2_swaps_per_tok", 0.0))
        t3_pt = float(eng.get("t3_swaps_per_tok", 0.0))
        dr_pt = float(eng.get("t3_drops_per_tok", 0.0))

        pf_last = float(srv.get("last_prefill_tok_s", 0.0))
        pf_avg = float(srv.get("avg_prefill_tok_s", 0.0))
        pf_toks = int(srv.get("last_prefill_tokens", 0))
        pf_ms = float(srv.get("last_prefill_ms", 0.0))

        oes = data.get("online_es", {})
        oes_line = (
            f"  Online ES   : {oes.get('status', 'off')} | gen={oes.get('generations', 0)} (acc={oes.get('accepts', 0)}) | "
            f"pf_core_k={oes.get('pf_core_k', 4)} | reuse={oes.get('batch_reuse', eng.get('prefill_batch_reuse', 1.0)):.2f}x | "
            f"dPPL pf={oes.get('prompt_dppl_pct', 0.0):+.2f}% cont={oes.get('cont_dppl_pct', 0.0):+.2f}%"
            if oes.get("enabled")
            else "  Online ES   : OFF"
        )

        lines = [
            "================================================================================",
            f"  MaxMod-Serve v0.14 Live Telemetry HUD  |  {data.get('model_id')} ({data.get('profile')})",
            "================================================================================",
            f"  Device      : {data.get('device')}   |  MTP-2: {'ON' if data.get('mtp_enabled') else 'OFF'}  |  MEP: {'ON' if data.get('mep_enabled') else 'OFF'}",
            f"  Memory      : VRAM {data.get('vram_used_gib', 0):.2f} GiB  |  Host RSS {data.get('rss_gib', 0):.2f} GiB",
            f"  KV Context  : {data.get('kv_pos', 0)} / {data.get('max_seq', 0)} toks  |  Prefix Snapshots: {data.get('prefix_snapshots', 0)}  (hits: {srv.get('prefix_cache_hits', 0)}, reused: {srv.get('prefix_tokens_reused', 0)})",
            "--------------------------------------------------------------------------------",
            f"  Prefill     : {pf_last:6.2f} tok/s last  ({pf_avg:6.2f} avg | {pf_toks} new toks in {pf_ms:.0f} ms | reuse={eng.get('prefill_batch_reuse', 1.0):.2f}x)",
            f"  Decode      : {srv.get('last_decode_tok_s', 0):6.2f} tok/s last  |  Last TTFT: {srv.get('last_ttft_ms', 0):7.1f} ms",
            f"  MTP-2 Accept: {100.0 * srv.get('last_mtp_accept_rate', eng.get('mtp_accept_rate', 0)):5.1f}%  (cum: {eng.get('mtp_accepted', 0)}/{eng.get('mtp_proposed', 0)})",
            f"  SSD I/O     : {ssd_mb_s:6.1f} MB/s live  ({ssd_mb:.1f} MB total)  |  Requests: {srv.get('requests_total', 0)}",
            "--------------------------------------------------------------------------------",
            f"  Tier-1 VRAM : {_bar(float(eng.get('gpu_hit_pct', 0)))}",
            f"  Tier-2 RAM  : {_bar(float(eng.get('ram_hit_pct', 0)))}",
            f"  Tier-3 NVMe : {_bar(float(eng.get('nvme_miss_pct', 0)))}  (PF hits: {eng.get('pf_hits', 0)})",
            "--------------------------------------------------------------------------------",
            f"  T2 Swap Rate: {_bar(t2_pct)}  ({t2_rate_s:6.1f}/s | {t2_pt:5.1f}/tok | {t2_cnt:,})",
            f"  T3 Swap Rate: {_bar(t3_pct)}  ({t3_rate_s:6.1f}/s | {t3_pt:5.1f}/tok | {t3_cnt:,})",
            f"  T3 Drop Rate: {_bar(dr_pct)}  ({dr_rate_s:6.1f}/s | {dr_pt:5.2f}/tok | {dr_cnt:,})  [Tot Swap: {tot_sw_pct:4.1f}%]",
            "--------------------------------------------------------------------------------",
            oes_line,
            "================================================================================",
        ]
        if once:
            print("\n".join(lines))
            return
        sys.stdout.write("\033[2J\033[H" + "\n".join(lines) + "\n")
        sys.stdout.flush()
        time.sleep(interval)
