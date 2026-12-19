"""
MaxMod Unified CLI (`maxmod`)
=============================
  maxmod serve <model> [--profile auto|p1|p2|p3] [--host 127.0.0.1] [--port 8080] [--max-seq 8192] [--no-mtp]
  maxmod convert <hf_dir> -o <out.mmpack> [--link-mode symlink|hardlink|copy]
  maxmod info [<model>]
  maxmod hud [--url http://127.0.0.1:8080/metrics] [--once]
  maxmod bench [--suite quick|full]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from maxmod_pkg.hardware import probe_hardware, select_tier_config, validate_mmpack_native
from maxmod_pkg.mmpack import DEFAULT_PACK_ROOT, list_mmpacks, load_mmpack


def _cmd_info(args: argparse.Namespace) -> int:
    hw = probe_hardware("", ssd_bench_ms=200)
    print("=== MaxMod Hardware Profile (C++20 libmaxmod_core) ===")
    print(f"  Device     : {hw.device_name} (unified={hw.unified_memory})")
    print(f"  VRAM       : {hw.gpu_vram_free_gib:.2f} / {hw.gpu_vram_total_gib:.2f} GiB free")
    print(f"  Host RAM   : {hw.host_ram_avail_gib:.2f} / {hw.host_ram_total_gib:.2f} GiB avail")
    print(f"  CPU        : {hw.cpu_physical_cores} physical cores / {hw.cpu_logical_threads} threads")
    print(f"  SSD Bench  : {hw.ssd_seq_bw_gbps:.2f} GB/s seq | {hw.ssd_rand_lat_us:.1f} us rand | dual_nvme={hw.dual_nvme_detected}")

    if args.model:
        pack = load_mmpack(args.model)
        ok, err = validate_mmpack_native(pack.pack_dir)
        tc = select_tier_config(hw, pack.arch, "auto")
        print(f"\n=== Model Package: {pack.pack_dir} ===")
        print(f"  Valid      : {ok} {err}")
        print(f"  Model ID   : {pack.model_id} (arch={pack.arch})")
        print(f"  Auto Tier  : {tc.profile_name} (VRAM={tc.vram_slots}, RAM_INT5={tc.ram_int5_slots}, RAM_Q4={tc.ram_q4_slots}, MTP={tc.enable_mtp})")
        print(json.dumps(pack.manifest, indent=2))
    else:
        packs = list_mmpacks(DEFAULT_PACK_ROOT)
        print(f"\n=== Installed .mmpack Bundles ({DEFAULT_PACK_ROOT}) ===")
        for pk in packs:
            ok, _ = validate_mmpack_native(pk.pack_dir)
            tc = select_tier_config(hw, pk.arch, "auto")
            print(f"  - {pk.model_id:20s} | arch={pk.arch:14s} | valid={ok} | auto={tc.profile_name} | {pk.pack_dir}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    from maxmod_pkg.convert import convert_hf_to_mmpack

    out = Path(args.output) if args.output else (DEFAULT_PACK_ROOT / f"{Path(args.hf_dir).name.lower()}.mmpack")
    convert_hf_to_mmpack(Path(args.hf_dir), out, link_mode=args.link_mode, export_mtp=not args.no_mtp)
    ok, err = validate_mmpack_native(out)
    print(f"[maxmod convert] Native C++20 manifest validation: ok={ok} {err}")
    return 0 if ok else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from maxmod_pkg.engine_runtime import MaxModRuntime
    from maxmod_pkg.server import create_app

    print(f"[maxmod serve] Loading '{args.model}' (profile={args.profile}, max_seq={args.max_seq}, mtp={not args.no_mtp})...", flush=True)
    runtime = MaxModRuntime(
        model_ref=args.model,
        profile=args.profile,
        max_seq=args.max_seq,
        enable_mtp=not args.no_mtp,
        mtp_drafts=args.mtp_drafts,
        mtp_temp_threshold=args.mtp_temp_threshold,
        enable_online_es=not args.no_online_es,
        start_online_es_bg=not args.no_online_es,
    )
    snap = runtime.telemetry_snapshot()
    print(
        f"[maxmod serve] Ready in {runtime.backend.load_time_s:.2f}s | model={snap['model_id']} | "
        f"profile={snap['profile']} | MTP-2={'ON' if snap['mtp_enabled'] else 'OFF'} | "
        f"VRAM={snap['vram_used_gib']:.2f} GiB | RSS={snap['rss_gib']:.2f} GiB",
        flush=True,
    )
    print(f"[maxmod serve] OpenAI API listening on http://{args.host}:{args.port}/v1", flush=True)
    print(f"[maxmod serve] Telemetry HUD: maxmod hud --url http://{args.host}:{args.port}/metrics", flush=True)

    app = create_app(runtime)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    finally:
        runtime.close()
    return 0


def _cmd_hud(args: argparse.Namespace) -> int:
    from maxmod_pkg.hud import run_hud

    run_hud(url=args.url, interval=args.interval, once=args.once)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import subprocess

    cmd = [sys.executable, "/home/ruti/dev/maxmod/tests/run_e2e_suite.py", "--suite", args.suite]
    return subprocess.call(cmd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="maxmod", description="MaxMod v14 Cross-Platform Serving Engine CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Show hardware profile and installed .mmpack bundles")
    p_info.add_argument("model", nargs="?", default=None)
    p_info.set_defaults(func=_cmd_info)

    p_conv = sub.add_parser("convert", help="Convert HuggingFace Qwen3.6/Qwen4 checkpoint into .mmpack")
    p_conv.add_argument("hf_dir", help="Path to HuggingFace model directory")
    p_conv.add_argument("-o", "--output", default=None, help="Output .mmpack directory")
    p_conv.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    p_conv.add_argument("--no-mtp", action="store_true")
    p_conv.set_defaults(func=_cmd_convert)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP/SSE serving engine")
    p_srv.add_argument("model", help="Model alias (qwen4-35b, qwen3.6-35b) or path to .mmpack")
    p_srv.add_argument("--profile", default="auto", choices=["auto", "p1", "p2", "p3"])
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--max-seq", type=int, default=8192)
    p_srv.add_argument("--no-mtp", action="store_true")
    p_srv.add_argument("--no-online-es", action="store_true", help="Disable background session-adaptive ES router optimization")
    p_srv.add_argument("--mtp-drafts", type=int, default=2)
    p_srv.add_argument("--mtp-temp-threshold", type=float, default=0.25)
    p_srv.add_argument("--log-level", default="info")
    p_srv.set_defaults(func=_cmd_serve)

    p_hud = sub.add_parser("hud", help="Attach live terminal telemetry HUD to a running server")
    p_hud.add_argument("--url", default="http://127.0.0.1:8080/metrics")
    p_hud.add_argument("--interval", type=float, default=0.5)
    p_hud.add_argument("--once", action="store_true")
    p_hud.set_defaults(func=_cmd_hud)

    p_bench = sub.add_parser("bench", help="Run the MaxMod end-to-end profiling & verification suite")
    p_bench.add_argument("--suite", choices=["quick", "full"], default="full")
    p_bench.set_defaults(func=_cmd_bench)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
