"""
Online Session-Adaptive Dual-Phase (Prefill + Decode) ES Router Optimizer
=========================================================================
Continuously optimizes the 3-tier MoE elastic router during live sessions using
Hardware-in-the-Loop (1+lambda)-ES with a multi-objective reward signal:
  - Prefill policy: optimizes batched B=4 throughput + batch-coalescing parallelization
    (more tolerant of slight prompt PPL drift while strictly guarding continuation PPL!)
  - Decode policy: optimizes B=1/MTP-2 throughput under a tight PPL guard so agentic
    reasoning, code, and tool-call accuracy remain rock-solid.
  - Zero-corruption live operation: snapshots & restores live KV+GDN+PLE state around
    every idle-time probe and yields immediately whenever a user request arrives.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class RewardConfig:
    w_prefill: float = 0.65            # Weight on prefill tok/s
    w_decode: float = 1.00             # Weight on decode tok/s
    alpha_parallel: float = 0.25       # Bonus multiplier for batch parallelization reuse factor
    tau_pf_nll: float = 0.060          # Prefill prompt NLL soft tolerance (~6% PPL)
    tau_cont_nll: float = 0.018        # Strict continuation decode NLL guard (~1.8% PPL)
    pf_soft_pen: float = 25.0
    pf_hard_pen: float = 450.0
    cont_soft_pen: float = 60.0
    cont_hard_pen: float = 900.0


@dataclass
class RouterGenome:
    """Compact 30-parameter dual-phase routing genome (4 layer groups x 10 layers/group)."""
    # Prefill (4 groups x 4 + 2 global = 18 params)
    pf_margin_t2: np.ndarray = field(default_factory=lambda: np.array([0.28, 0.34, 0.36, 0.32], dtype=np.float32))
    pf_margin_t3: np.ndarray = field(default_factory=lambda: np.array([0.60, 0.72, 0.76, 0.68], dtype=np.float32))
    pf_drop_t3: np.ndarray = field(default_factory=lambda: np.array([0.04, 0.06, 0.07, 0.05], dtype=np.float32))
    pf_coalesce_margin: np.ndarray = field(default_factory=lambda: np.array([0.32, 0.42, 0.46, 0.38], dtype=np.float32))
    pf_coalesce_bonus: float = 0.45
    pf_core_k: float = 3.0  # Rounded to int in [2, 4]
    pf_force_plane_a: bool = True
    pf_bias_t2: float = 0.35
    pf_bias_t3: float = 0.80

    # Decode (4 groups x 3 = 12 params; core_k strictly locked at 4!)
    dec_margin_t2: np.ndarray = field(default_factory=lambda: np.array([0.18, 0.22, 0.24, 0.20], dtype=np.float32))
    dec_margin_t3: np.ndarray = field(default_factory=lambda: np.array([0.42, 0.50, 0.54, 0.46], dtype=np.float32))
    dec_drop_t3: np.ndarray = field(default_factory=lambda: np.array([0.025, 0.035, 0.040, 0.030], dtype=np.float32))
    dec_core_k: int = 4
    dec_bias_t2: float = 0.25
    dec_bias_t3: float = 0.60
    dec_cold_q4_thresh: float = 0.14
    dec_force_plane_a: bool = False

    def clone(self) -> "RouterGenome":
        return RouterGenome(
            pf_margin_t2=self.pf_margin_t2.copy(),
            pf_margin_t3=self.pf_margin_t3.copy(),
            pf_drop_t3=self.pf_drop_t3.copy(),
            pf_coalesce_margin=self.pf_coalesce_margin.copy(),
            pf_coalesce_bonus=float(self.pf_coalesce_bonus),
            pf_core_k=float(self.pf_core_k),
            pf_force_plane_a=bool(self.pf_force_plane_a),
            pf_bias_t2=float(self.pf_bias_t2),
            pf_bias_t3=float(self.pf_bias_t3),
            dec_margin_t2=self.dec_margin_t2.copy(),
            dec_margin_t3=self.dec_margin_t3.copy(),
            dec_drop_t3=self.dec_drop_t3.copy(),
            dec_core_k=int(self.dec_core_k),
            dec_bias_t2=float(self.dec_bias_t2),
            dec_bias_t3=float(self.dec_bias_t3),
            dec_cold_q4_thresh=float(self.dec_cold_q4_thresh),
            dec_force_plane_a=bool(self.dec_force_plane_a),
        )

    @classmethod
    def from_static_profile(cls, es_dict: Dict[str, Any], profile_name: str = "P1_Desktop_12G") -> "RouterGenome":
        """Initialize from a validated static Phase 3 ES profile."""
        g = cls()
        if es_dict:
            m2 = np.array(es_dict.get("margin_t2", [0.20] * 40), dtype=np.float32)
            m3 = np.array(es_dict.get("margin_t3", [0.45] * 40), dtype=np.float32)
            dr = np.array(es_dict.get("drop_t3_w_thresh", [0.03] * 40), dtype=np.float32)
            g.dec_margin_t2 = np.array([float(m2[i * 10 : (i + 1) * 10].mean()) for i in range(4)], dtype=np.float32)
            g.dec_margin_t3 = np.array([float(m3[i * 10 : (i + 1) * 10].mean()) for i in range(4)], dtype=np.float32)
            g.dec_drop_t3 = np.array([float(dr[i * 10 : (i + 1) * 10].mean()) for i in range(4)], dtype=np.float32)
            g.dec_core_k = int(es_dict.get("core_k", 4))
            g.dec_bias_t2 = float(np.mean(es_dict.get("bias_t2", [0.25])))
            g.dec_bias_t3 = float(np.mean(es_dict.get("bias_t3", [0.55])))
            g.dec_cold_q4_thresh = float(es_dict.get("cold_q4_thresh", 0.14))
            g.dec_force_plane_a = bool(es_dict.get("force_plane_a", False))
            # Seed prefill slightly wider than decode + batch coalescing active
            g.pf_margin_t2 = np.clip(g.dec_margin_t2 * 1.45, 0.0, 0.70)
            g.pf_margin_t3 = np.clip(g.dec_margin_t3 * 1.45, 0.0, 1.10)
            g.pf_drop_t3 = np.clip(g.dec_drop_t3 * 1.60, 0.0, 0.14)
            g.pf_coalesce_margin = np.clip(g.dec_margin_t3 * 0.85, 0.15, 0.90)
            g.pf_coalesce_bonus = 0.45
            g.pf_core_k = 3.0 if "P1" not in profile_name else 3.0
        if "P3" in profile_name:
            g.dec_bias_t2 = 0.0
            g.pf_bias_t2 = 0.0
            g.dec_margin_t2[:] = 0.0
            g.pf_margin_t2[:] = 0.0
            g.dec_force_plane_a = True
        return g

    def mutate(self, rng: np.random.Generator, scale: float = 1.0, phase: str = "both") -> "RouterGenome":
        """Gaussian mutation with bounded constraints; phase in ('prefill', 'decode', 'both')."""
        c = self.clone()
        if phase in ("prefill", "both"):
            c.pf_margin_t2 = np.clip(c.pf_margin_t2 + rng.normal(0.0, 0.08 * scale, 4), 0.0, 0.75).astype(np.float32)
            c.pf_margin_t3 = np.clip(c.pf_margin_t3 + rng.normal(0.0, 0.12 * scale, 4), 0.0, 1.25).astype(np.float32)
            c.pf_drop_t3 = np.clip(c.pf_drop_t3 + rng.normal(0.0, 0.020 * scale, 4), 0.0, 0.16).astype(np.float32)
            c.pf_coalesce_margin = np.clip(c.pf_coalesce_margin + rng.normal(0.0, 0.10 * scale, 4), 0.0, 1.00).astype(np.float32)
            c.pf_coalesce_bonus = float(np.clip(c.pf_coalesce_bonus + rng.normal(0.0, 0.12 * scale), 0.0, 1.20))
            c.pf_core_k = float(np.clip(c.pf_core_k + rng.normal(0.0, 0.45 * scale), 2.0, 4.3))
        if phase in ("decode", "both"):
            c.dec_margin_t2 = np.clip(c.dec_margin_t2 + rng.normal(0.0, 0.05 * scale, 4), 0.0, 0.45).astype(np.float32)
            c.dec_margin_t3 = np.clip(c.dec_margin_t3 + rng.normal(0.0, 0.07 * scale, 4), 0.0, 0.75).astype(np.float32)
            c.dec_drop_t3 = np.clip(c.dec_drop_t3 + rng.normal(0.0, 0.012 * scale, 4), 0.0, 0.09).astype(np.float32)
        return c

    def expand_40(self, arr4: np.ndarray) -> List[float]:
        return [float(arr4[l // 10]) for l in range(40)]

    def apply_to_backend(self, backend: Any) -> None:
        """Apply both Prefill and Decode policies to Qwen4MtpBackend."""
        # 1. Decode policy
        b2_d = [self.dec_bias_t2 if self.dec_margin_t2[l // 10] > 0.01 else 0.0 for l in range(40)]
        b3_d = [self.dec_bias_t3 if self.dec_margin_t3[l // 10] > 0.01 else 0.0 for l in range(40)]
        backend.set_tier_routing_arrays(
            True,
            int(self.dec_core_k),
            b2_d,
            b3_d,
            self.expand_40(self.dec_margin_t2),
            self.expand_40(self.dec_margin_t3),
            self.expand_40(self.dec_drop_t3),
            cold_q4_thresh=float(self.dec_cold_q4_thresh),
            force_plane_a=bool(self.dec_force_plane_a),
        )
        # 2. Dedicated Prefill policy (with 2-pass batch coalescing!)
        if hasattr(backend, "set_prefill_routing_arrays"):
            b2_p = [self.pf_bias_t2 if self.pf_margin_t2[l // 10] > 0.01 else 0.0 for l in range(40)]
            b3_p = [self.pf_bias_t3 if self.pf_margin_t3[l // 10] > 0.01 else 0.0 for l in range(40)]
            pf_ck = int(np.clip(round(self.pf_core_k), 2, 4))
            backend.set_prefill_routing_arrays(
                True,
                pf_ck,
                b2_p,
                b3_p,
                self.expand_40(self.pf_margin_t2),
                self.expand_40(self.pf_margin_t3),
                self.expand_40(self.pf_drop_t3),
                self.expand_40(self.pf_coalesce_margin),
                float(self.pf_coalesce_bonus),
                cold_q4_thresh=0.22,
                force_plane_a=bool(self.pf_force_plane_a),
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prefill": {
                "core_k": int(np.clip(round(self.pf_core_k), 2, 4)),
                "core_k_raw": round(float(self.pf_core_k), 3),
                "margin_t2": [round(float(x), 4) for x in self.pf_margin_t2],
                "margin_t3": [round(float(x), 4) for x in self.pf_margin_t3],
                "drop_t3": [round(float(x), 4) for x in self.pf_drop_t3],
                "coalesce_margin": [round(float(x), 4) for x in self.pf_coalesce_margin],
                "coalesce_bonus": round(float(self.pf_coalesce_bonus), 4),
                "force_plane_a": bool(self.pf_force_plane_a),
                "bias_t2": round(float(self.pf_bias_t2), 4),
                "bias_t3": round(float(self.pf_bias_t3), 4),
            },
            "decode": {
                "core_k": int(self.dec_core_k),
                "margin_t2": [round(float(x), 4) for x in self.dec_margin_t2],
                "margin_t3": [round(float(x), 4) for x in self.dec_margin_t3],
                "drop_t3": [round(float(x), 4) for x in self.dec_drop_t3],
                "cold_q4_thresh": round(float(self.dec_cold_q4_thresh), 4),
                "force_plane_a": bool(self.dec_force_plane_a),
                "bias_t2": round(float(self.dec_bias_t2), 4),
                "bias_t3": round(float(self.dec_bias_t3), 4),
            },
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RouterGenome":
        pf = d.get("prefill", {})
        dc = d.get("decode", {})
        return cls(
            pf_margin_t2=np.array(pf.get("margin_t2", [0.28, 0.34, 0.36, 0.32]), dtype=np.float32),
            pf_margin_t3=np.array(pf.get("margin_t3", [0.60, 0.72, 0.76, 0.68]), dtype=np.float32),
            pf_drop_t3=np.array(pf.get("drop_t3", [0.04, 0.06, 0.07, 0.05]), dtype=np.float32),
            pf_coalesce_margin=np.array(pf.get("coalesce_margin", [0.32, 0.42, 0.46, 0.38]), dtype=np.float32),
            pf_coalesce_bonus=float(pf.get("coalesce_bonus", 0.45)),
            pf_core_k=float(pf.get("core_k_raw", pf.get("core_k", 3.0))),
            pf_force_plane_a=bool(pf.get("force_plane_a", True)),
            pf_bias_t2=float(pf.get("bias_t2", 0.35)),
            pf_bias_t3=float(pf.get("bias_t3", 0.80)),
            dec_margin_t2=np.array(dc.get("margin_t2", [0.18, 0.22, 0.24, 0.20]), dtype=np.float32),
            dec_margin_t3=np.array(dc.get("margin_t3", [0.42, 0.50, 0.54, 0.46]), dtype=np.float32),
            dec_drop_t3=np.array(dc.get("drop_t3", [0.025, 0.035, 0.040, 0.030]), dtype=np.float32),
            dec_core_k=int(dc.get("core_k", 4)),
            dec_bias_t2=float(dc.get("bias_t2", 0.25)),
            dec_bias_t3=float(dc.get("bias_t3", 0.60)),
            dec_cold_q4_thresh=float(dc.get("cold_q4_thresh", 0.14)),
            dec_force_plane_a=bool(dc.get("force_plane_a", False)),
        )


def compute_es_reward(probe: Dict[str, float], exact_base: Dict[str, float], cfg: RewardConfig) -> float:
    """Multi-objective reward balancing prefill speed+parallelization, decode speed, and asymmetric PPL guards."""
    d_pf = max(0.0, probe["prompt_nll"] - exact_base["prompt_nll"])
    d_cont = max(0.0, probe["cont_nll"] - exact_base["cont_nll"])

    # Speed + batch-parallelization reward
    par_mult = 1.0 + cfg.alpha_parallel * max(0.0, probe["batch_reuse"] - 1.0)
    speed_score = cfg.w_prefill * probe["prefill_tok_s"] * par_mult + cfg.w_decode * probe["decode_tok_s"]

    # Asymmetric PPL penalties: slightly tolerant on prompt prefill, strict on decode continuation!
    pf_pen = cfg.pf_soft_pen * d_pf + cfg.pf_hard_pen * max(0.0, d_pf - cfg.tau_pf_nll)
    cont_pen = cfg.cont_soft_pen * d_cont + cfg.cont_hard_pen * max(0.0, d_cont - cfg.tau_cont_nll)
    return float(speed_score - pf_pen - cont_pen)


class OnlineRouterES:
    """
    Live Session-Adaptive ES Optimizer.
    - Observes incoming session prompt tokens into a ring buffer.
    - Runs idle-time (1+1) / (1+lambda) ES probes safely using snapshot/restore of live KV+GDN+PLE state.
    - Immediately yields to incoming user requests.
    - Automatically persists best session-tuned policy to disk.
    """

    def __init__(
        self,
        backend: Any,
        lock: threading.Lock,
        initial_genome: RouterGenome,
        reward_cfg: Optional[RewardConfig] = None,
        persist_path: Optional[Path] = None,
        idle_delay_s: float = 2.0,
        probe_prefill_len: int = 64,
        probe_decode_len: int = 24,
        seed: int = 42,
        is_busy_fn: Optional[Callable[[], bool]] = None,
    ):
        self.backend = backend
        self.lock = lock
        self.best_genome = initial_genome.clone()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.persist_path = persist_path
        self.idle_delay_s = idle_delay_s
        self.probe_prefill_len = probe_prefill_len
        self.probe_decode_len = probe_decode_len
        self.rng = np.random.default_rng(seed)
        self.is_busy_fn = is_busy_fn

        # Load previously persisted session policy if present
        if self.persist_path and self.persist_path.exists():
            try:
                saved = json.loads(self.persist_path.read_text())
                if "genome" in saved:
                    self.best_genome = RouterGenome.from_dict(saved["genome"])
            except Exception:
                pass

        # Apply initial dual policy immediately
        self.best_genome.apply_to_backend(self.backend)

        # Replay buffer of recent session prompt windows (each length >= probe_prefill_len + probe_decode_len + 1)
        self._replay: Deque[List[int]] = deque(maxlen=12)
        self._replay_version = 0
        self._calibrated_version = -1
        self._exact_base: Optional[Dict[str, float]] = None
        self._best_probe: Optional[Dict[str, float]] = None
        self._best_reward: float = -1e9

        # Adaptive ES state (1/5th success rule)
        self.sigma_scale: float = 1.0
        self.generations: int = 0
        self.accepts: int = 0
        self.rejects: int = 0
        self.last_request_t: float = time.perf_counter()
        self.last_probe_ms: float = 0.0
        self.status_msg: str = "idle_waiting_for_prompts"
        self.history: List[Dict[str, Any]] = []

        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def observe_prompt(self, prompt_ids: List[int]) -> None:
        """Record a slice of an incoming session prompt for online ES optimization."""
        self.last_request_t = time.perf_counter()
        need = self.probe_prefill_len + self.probe_decode_len + 1
        if len(prompt_ids) < 32:
            return
        # Extract up to 2 diverse slices (beginning + recent suffix) from long agentic prompts
        if len(prompt_ids) >= need:
            window = [int(x) for x in prompt_ids[-need:]]
        else:
            window = [int(x) for x in prompt_ids]
        # Avoid duplicates
        if self._replay and self._replay[-1] == window:
            return
        self._replay.append(window)
        self._replay_version += 1
        # Gently re-heat sigma on new session traffic so ES can adapt to domain shifts!
        self.sigma_scale = max(self.sigma_scale, 0.75)

    def _select_probe_window(self) -> Optional[List[int]]:
        if not self._replay:
            return None
        # Focus on the most recent session window (adapts fastest to current task/domain!)
        return self._replay[-1]

    def _eval_genome_on_window(self, genome: Optional[RouterGenome], toks: List[int]) -> Dict[str, float]:
        """Evaluate a genome (or Exact if genome is None) on toks while preserving live engine state."""
        t0 = time.perf_counter()
        need_pf = min(self.probe_prefill_len, max(8, len(toks) - 9))
        # Ensure we don't corrupt live session state: snapshot before, restore after!
        had_state = self.backend.pos() > 0
        snap = self.backend.save_snapshot() if had_state else None
        try:
            if genome is None:
                self.backend.set_tier_routing(enabled=False)
                if hasattr(self.backend, "clear_prefill_routing"):
                    self.backend.clear_prefill_routing()
            else:
                genome.apply_to_backend(self.backend)

            probe = self.backend.eval_prefill_decode_probe(toks, n_prefill=need_pf, b_prefill=4, disable_ple=False)
            self.last_probe_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return probe
        finally:
            if snap is not None:
                self.backend.restore_snapshot(snap)
                self.backend.free_snapshot(snap)
            else:
                self.backend.reset()
            # Always re-apply incumbent best genome after probe
            self.best_genome.apply_to_backend(self.backend)

    def step_once(self, phase: Optional[str] = None, acquire_lock: bool = True) -> Optional[Dict[str, Any]]:
        """Run one safe (1+1)-ES optimization step on the active session window."""
        window = self._select_probe_window()
        if window is None or len(window) < 24:
            return None

        ctx = self.lock if acquire_lock else _NullLock()
        with ctx:
            if self.is_busy_fn and self.is_busy_fn():
                return None

            # 1. Calibrate Exact + Incumbent on current session window if replay updated
            if self._calibrated_version != self._replay_version or self._exact_base is None:
                self.status_msg = "calibrating_session_baseline"
                self._exact_base = self._eval_genome_on_window(None, window)
                self._best_probe = self._eval_genome_on_window(self.best_genome, window)
                self._best_reward = compute_es_reward(self._best_probe, self._exact_base, self.reward_cfg)
                self._calibrated_version = self._replay_version
                self.status_msg = "optimizing"

            # 2. Alternate prefill / decode / joint mutations (heavier weight on prefill parallelization!)
            if phase is None:
                cycle = ("prefill", "prefill", "decode", "both")
                phase = cycle[self.generations % len(cycle)]

            cand = self.best_genome.mutate(self.rng, scale=self.sigma_scale, phase=phase)
            probe = self._eval_genome_on_window(cand, window)
            rew = compute_es_reward(probe, self._exact_base, self.reward_cfg)
            self.generations += 1

            accepted = rew > self._best_reward
            if accepted:
                self.best_genome = cand
                self._best_probe = probe
                self._best_reward = rew
                self.accepts += 1
                self.sigma_scale = min(1.6, self.sigma_scale * 1.15)
                self.best_genome.apply_to_backend(self.backend)
                self._persist()
            else:
                self.rejects += 1
                self.sigma_scale = max(0.25, self.sigma_scale * 0.94)

            rec = {
                "gen": self.generations,
                "phase": phase,
                "accepted": accepted,
                "reward": round(rew, 3),
                "best_reward": round(self._best_reward, 3),
                "pf_tok_s": round(probe["prefill_tok_s"], 2),
                "dec_tok_s": round(probe["decode_tok_s"], 2),
                "batch_reuse": round(probe["batch_reuse"], 3),
                "prompt_dnll": round(probe["prompt_nll"] - self._exact_base["prompt_nll"], 4),
                "cont_dnll": round(probe["cont_nll"] - self._exact_base["cont_nll"], 4),
                "pf_core_k": int(np.clip(round(self.best_genome.pf_core_k), 2, 4)),
                "sigma": round(self.sigma_scale, 3),
                "probe_ms": self.last_probe_ms,
            }
            self.history.append(rec)
            if len(self.history) > 64:
                self.history.pop(0)
            self.status_msg = "active_adapted" if self.accepts > 0 else "active_exploring"
            return rec

    def _persist(self) -> None:
        if not self.persist_path:
            return
        try:
            payload = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "generations": self.generations,
                "accepts": self.accepts,
                "best_reward": round(self._best_reward, 3),
                "best_probe": self._best_probe,
                "exact_base": self._exact_base,
                "genome": self.best_genome.to_dict(),
            }
            self.persist_path.write_text(json.dumps(payload, indent=2))
        except Exception:
            pass

    def start_background(self, max_gens_per_window: int = 8) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_ev.clear()

        def _loop():
            gens_on_ver = 0
            last_ver = -1
            while not self._stop_ev.is_set():
                time.sleep(0.5)
                if self._stop_ev.is_set():
                    break
                if not self._replay:
                    continue
                if self.is_busy_fn and self.is_busy_fn():
                    continue
                if (time.perf_counter() - self.last_request_t) < self.idle_delay_s:
                    continue
                if self._replay_version != last_ver:
                    last_ver = self._replay_version
                    gens_on_ver = 0
                if gens_on_ver >= max_gens_per_window:
                    self.status_msg = "converged_idle"
                    continue
                try:
                    rec = self.step_once(acquire_lock=True)
                    if rec is not None:
                        gens_on_ver += 1
                except Exception:
                    pass

        self._thread = threading.Thread(target=_loop, name="maxmod-online-es", daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        self._stop_ev.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def snapshot(self) -> Dict[str, Any]:
        bp = self._best_probe or {}
        eb = self._exact_base or {}
        return {
            "enabled": True,
            "status": self.status_msg,
            "generations": self.generations,
            "accepts": self.accepts,
            "rejects": self.rejects,
            "sigma": round(self.sigma_scale, 3),
            "replay_windows": len(self._replay),
            "best_reward": round(self._best_reward, 2) if self._best_reward > -1e8 else 0.0,
            "pf_core_k": int(np.clip(round(self.best_genome.pf_core_k), 2, 4)),
            "pf_coalesce_bonus": round(float(self.best_genome.pf_coalesce_bonus), 2),
            "pf_tok_s": round(float(bp.get("prefill_tok_s", 0.0)), 2),
            "dec_tok_s": round(float(bp.get("decode_tok_s", 0.0)), 2),
            "batch_reuse": round(float(bp.get("batch_reuse", 0.0)), 2),
            "prompt_dppl_pct": round(100.0 * (math.exp(max(0.0, bp.get("prompt_nll", 0.0) - eb.get("prompt_nll", 0.0))) - 1.0), 2)
            if bp and eb else 0.0,
            "cont_dppl_pct": round(100.0 * (math.exp(max(0.0, bp.get("cont_nll", 0.0) - eb.get("cont_nll", 0.0))) - 1.0), 2)
            if bp and eb else 0.0,
            "last_probe_ms": self.last_probe_ms,
        }


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
