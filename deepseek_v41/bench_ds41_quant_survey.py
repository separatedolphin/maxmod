#!/usr/bin/env python3
"""
Stage 1: Survey & Benchmark of sub-1.56 bpw Quantization Schemes
on real DeepSeek-V4.1-Flash-1214 UD-IQ1_S expert matrices.
Measures BOTH physical packed bytes (fixed-stride, O_DIRECT-friendly)
AND entropy-coded bytes, plus exact rel_l2, cosine similarity, and
output-space activation error ||Wx - Wq x|| / ||Wx||.
"""
import ctypes, math, os, struct, sys, zlib
import numpy as np

# Load ggml-cpu dequant helpers
LIB_CPU = ctypes.CDLL("/home/ruti/dev/maxmod/baselines/llama.cpp/build/bin/libggml-cpu.so")
LIB_BASE = ctypes.CDLL("/home/ruti/dev/maxmod/baselines/llama.cpp/build/bin/libggml-base.so")
LIB_CPU.ggml_cpu_init.argtypes = []
LIB_CPU.ggml_cpu_init()
LIB_CPU.dequantize_row_iq1_s.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
LIB_CPU.dequantize_row_iq2_xxs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

SHARDS = {
    2: "/nvme2/models/ds41_iq1s/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00005.gguf",
    3: "/home/ruti/ds41_nvme0/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00003-of-00005.gguf",
    4: "/home/ruti/ds41_nvme0/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00004-of-00005.gguf",
}

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")

def skip_val(f, t):
    if t in (0, 1, 7): f.read(1)
    elif t in (2, 3): f.read(2)
    elif t in (4, 5, 6): f.read(4)
    elif t in (10, 11, 12): f.read(8)
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]; f.read(n)
    elif t == 9:
        at = struct.unpack("<I", f.read(4))[0]
        ln = struct.unpack("<Q", f.read(8))[0]
        for _ in range(ln): skip_val(f, at)

def find_tensor(shard_idx, target_name):
    path = SHARDS[shard_idx]
    with open(path, "rb") as f:
        f.read(4); struct.unpack("<I", f.read(4))
        nt, nkv = struct.unpack("<QQ", f.read(16))
        align = 32
        for _ in range(nkv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(f, vt)
        ts = []
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            ts.append((name, dims, tt, off))
        pos = f.tell()
        data_start = (pos + align - 1) & ~(align - 1)
        for name, dims, tt, off in ts:
            if name == target_name:
                bsz = 50 if tt == 19 else 66
                nb02 = (dims[0] * dims[1] // 256) * bsz
                return path, data_start + off, nb02, tt, dims
    return None

def load_expert(tname, exp_id=0):
    res = None
    for si in (2, 3, 4):
        res = find_tensor(si, tname)
        if res is not None:
            break
    if res is None:
        raise RuntimeError(f"tensor {tname} not found in shards 2..4")
    path, doff, nb02, tt, dims = res
    with open(path, "rb") as f:
        f.seek(doff + exp_id * nb02)
        raw = f.read(nb02)
    n_elems = dims[0] * dims[1]
    out = np.empty(n_elems, dtype=np.float32)
    if tt == 19:
        LIB_CPU.dequantize_row_iq1_s(raw, out.ctypes.data, n_elems)
    else:
        LIB_CPU.dequantize_row_iq2_xxs(raw, out.ctypes.data, n_elems)
    return raw, out.reshape(dims[1], dims[0]), tt, nb02

def metrics(W, Wq, X):
    diff = W - Wq
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(W) + 1e-30))
    cos = float(np.sum(W * Wq) / (np.linalg.norm(W) * np.linalg.norm(Wq) + 1e-30))
    # Activation-space error on Gaussian input vectors X (in_dim, 8)
    Y = W @ X
    Yq = Wq @ X
    act_err = float(np.linalg.norm(Y - Yq) / (np.linalg.norm(Y) + 1e-30))
    act_cos = float(np.sum(Y * Yq) / (np.linalg.norm(Y) * np.linalg.norm(Yq) + 1e-30))
    # Mean bias ratio (catches DC bias bugs like 0 -> +1!)
    bias = float(np.mean(Wq) / (np.std(W) + 1e-30))
    return rel_l2, cos, act_err, act_cos, bias

def shannon_entropy_trits(t):
    n = t.size
    _, cnts = np.unique(t, return_counts=True)
    p = cnts / n
    return float(-np.sum(p * np.log2(p + 1e-30)))

def run_suite(name, raw, W, tt, nb02):
    H, D = W.shape
    N = W.size
    rng = np.random.default_rng(1234)
    X = rng.standard_normal((D, 8)).astype(np.float32)
    base_bpw = (nb02 * 8) / N
    print(f"\n=== {name} (type={tt} {'IQ1_S' if tt==19 else 'IQ2_XXS'}, {nb02/1024/1024:.3f} MiB, {base_bpw:.4f} bpw, zeros={(W==0).mean()*100:.1f}%) ===")
    print(f"{'Scheme':<38} {'bpw':>7} {'MiB':>6} {'rel_l2':>7} {'cos':>7} {'act_l2':>7} {'act_c':>7} {'bias':>7}")
    print("-" * 96)

    # 0. Raw baseline + lossless zlib check
    zlen = len(zlib.compress(raw, level=1))
    print(f"{'Baseline (raw unmodified)':<38} {base_bpw:7.3f} {nb02/1048576:6.3f} {0.0:7.4f} {1.0:7.4f} {0.0:7.4f} {1.0:7.4f} {float(np.mean(W)/(np.std(W)+1e-30)):+7.3f}")
    print(f"{'Lossless zlib-1 on raw bytes':<38} {zlen*8/N:7.3f} {zlen/1048576:6.3f} {0.0:7.4f} {1.0:7.4f} {0.0:7.4f} {1.0:7.4f} {0.0:+7.3f}")

    def report(label, bpw, Wq):
        r, c, ar, ac, b = metrics(W, Wq, X)
        mib = (bpw * N / 8) / 1048576
        print(f"{label:<38} {bpw:7.3f} {mib:6.3f} {r:7.4f} {c:7.4f} {ar:7.4f} {ac:7.4f} {b:+7.3f}")

    wf = W.reshape(-1)

    # 1. Old 1-bit sign g128 (0 -> +1 bug)
    g = wf.reshape(-1, 128)
    s = np.mean(np.abs(g), axis=1, keepdims=True)
    Wq = (np.where(g >= 0, 1.0, -1.0) * s).reshape(H, D)
    report("1-bit sign g128 (0->+1, OLD)", 1.0 + 16/128, Wq)

    # 2. 1-bit sign g128 (0 -> alternating +-1, NO DC bias)
    alt = np.tile(np.array([1.0, -1.0], dtype=np.float32), N // 2).reshape(-1, 128)
    sgn = np.where(g > 0, 1.0, np.where(g < 0, -1.0, alt))
    # Optimal least-squares scale for fixed sign vector: mean(|w|)
    Wq = (sgn * s).reshape(H, D)
    report("1-bit sign g128 (0->alt, fixed)", 1.0 + 16/128, Wq)

    # 3. 1-bit sign g128 with mean-shift (ARB-LLM style: mu + s*sign(w-mu))
    mu = np.mean(g, axis=1, keepdims=True)
    gc = g - mu
    sc = np.mean(np.abs(gc), axis=1, keepdims=True)
    Wq = (mu + np.where(gc >= 0, sc, -sc)).reshape(H, D)
    report("1-bit mean-shift g128 (mu+s*sgn)", 1.0 + 32/128, Wq)

    # 4. 1-bit sign g32 (finer scale)
    g32 = wf.reshape(-1, 32)
    s32 = np.mean(np.abs(g32), axis=1, keepdims=True)
    alt32 = np.tile(np.array([1.0, -1.0], dtype=np.float32), N // 2).reshape(-1, 32)
    Wq = (np.where(g32 > 0, 1.0, np.where(g32 < 0, -1.0, alt32)) * s32).reshape(H, D)
    report("1-bit sign g32 (0->alt)", 1.0 + 16/32, Wq)

    # 5. Optimal 2-bit-like BiLLM salient 1% (FP16) + 1-bit g128 bulk
    #    1% * 16b + 1% * 12b(idx)? Wait: real row/bitmap cost for 1% salient = 0.16 + ~0.08 = 0.24 bpw
    abs_g = np.abs(g)
    thr99 = np.quantile(abs_g, 0.99, axis=1, keepdims=True)
    sal = abs_g >= thr99
    bulk_s = np.sum(np.where(~sal, abs_g, 0.0), axis=1, keepdims=True) / (np.sum(~sal, axis=1, keepdims=True) + 1e-6)
    Wq = np.where(sal, g, sgn * bulk_s).reshape(H, D)
    report("BiLLM-1% salient + 1-bit g128", 1.125 + 0.24, Wq)

    # 6. 2:4 Structured Sparse 1-bit (EXPLICIT ZEROS, NO entropy coding!)
    #    In each 4-weight block: pick top-2 by |w|, store pattern (C(4,2)=6) + 2 signs = 24 states!
    #    3 blocks packed into 14 bits (24^3=13824 < 16384=2^14) => 1.167 bpw + 0.125 (g128 FP16) = 1.292 bpw!
    g4 = wf.reshape(-1, 4)
    idx_top2 = np.argpartition(np.abs(g4), 2, axis=1)[:, 2:]
    mask = np.zeros_like(g4, dtype=np.float32)
    rows = np.arange(g4.shape[0])[:, None]
    mask[rows, idx_top2] = 1.0
    nz = g4 * mask
    # Optimal g128 scale over nonzero positions ONLY
    nz_g = nz.reshape(-1, 128)
    nz_cnt = np.sum(nz_g != 0, axis=1, keepdims=True)
    s_nz = np.sum(np.abs(nz_g), axis=1, keepdims=True) / (nz_cnt + 1e-6)
    Wq = (np.sign(nz_g) * s_nz).reshape(H, D)
    report("2:4 Sparse 1-bit g128 (FIXED PACK)", 14/12 + 16/128, Wq)

    # 7. 2:4 Sparse 1-bit g64 (slightly finer scale)
    nz_g64 = nz.reshape(-1, 64)
    s_nz64 = np.sum(np.abs(nz_g64), axis=1, keepdims=True) / (np.sum(nz_g64 != 0, axis=1, keepdims=True) + 1e-6)
    Wq = (np.sign(nz_g64) * s_nz64).reshape(H, D)
    report("2:4 Sparse 1-bit g64 (FIXED PACK)", 14/12 + 16/64, Wq)

    # 8. 1:4 Structured Sparse 1-bit (4 pos * 2 signs = 8 states = 3 bits / 4w = 0.75 bpw!)
    idx_top1 = np.argmax(np.abs(g4), axis=1)
    mask1 = np.zeros_like(g4, dtype=np.float32)
    mask1[np.arange(g4.shape[0]), idx_top1] = 1.0
    nz1 = (g4 * mask1).reshape(-1, 128)
    s_nz1 = np.sum(np.abs(nz1), axis=1, keepdims=True) / (np.sum(nz1 != 0, axis=1, keepdims=True) + 1e-6)
    Wq = (np.sign(nz1) * s_nz1).reshape(H, D)
    report("1:4 Sparse 1-bit g128 (FIXED 0.875)", 3/4 + 16/128, Wq)

    # 9. Ternary {-1,0,+1} optimal threshold g128 (BitNet / QMoE style)
    #    Test 3 sparsity targets via threshold alpha * mean(|w|)
    for label, frac in [("Ternary g128 (opt ~50%z, entropy)", 0.70),
                        ("Ternary g128 (~62%z, entropy)", 0.90),
                        ("Ternary g128 (~75%z, entropy)", 1.15)]:
        if tt == 19 and frac == 0.70:
            # For IQ1_S which already has ~40-50% exact zeros, keep exact 0 -> 0
            t = np.sign(g)
        else:
            thr = frac * s
            t = np.where(np.abs(g) >= thr, np.sign(g), 0.0)
        tsum = np.sum(np.abs(t), axis=1, keepdims=True)
        sc_t = np.sum(g * t, axis=1, keepdims=True) / (tsum + 1e-6)
        Wq = (t * sc_t).reshape(H, D)
        ent = shannon_entropy_trits(t)
        zpct = float((t == 0).mean() * 100)
        report(f"{label[:27]} z={zpct:.0f}%", ent + 16/128, Wq)

    # 10. 3:8 Structured Sparse 1-bit (C(8,3)=56, 56*8=448 < 512=2^9 => 9/8=1.125 bpw!)
    g8 = wf.reshape(-1, 8)
    idx_top3 = np.argpartition(np.abs(g8), 5, axis=1)[:, 5:]
    mask3 = np.zeros_like(g8, dtype=np.float32)
    mask3[np.arange(g8.shape[0])[:, None], idx_top3] = 1.0
    nz3 = (g8 * mask3).reshape(-1, 128)
    s_nz3 = np.sum(np.abs(nz3), axis=1, keepdims=True) / (np.sum(nz3 != 0, axis=1, keepdims=True) + 1e-6)
    Wq = (np.sign(nz3) * s_nz3).reshape(H, D)
    report("3:8 Sparse 1-bit g128 (FIXED PACK)", 9/8 + 16/128, Wq)

    # 11. 4:8 Structured Sparse 1-bit (C(8,4)=70, 70*16=1120 < 2048=2^11 => 11/8=1.375 bpw;
    #     OR 1120*1120*1120 = 1.40e9 < 2^31? 2^30.4 -> 31/24=1.292 bpw!)
    idx_top4 = np.argpartition(np.abs(g8), 4, axis=1)[:, 4:]
    mask4 = np.zeros_like(g8, dtype=np.float32)
    mask4[np.arange(g8.shape[0])[:, None], idx_top4] = 1.0
    nz4 = (g8 * mask4).reshape(-1, 128)
    s_nz4 = np.sum(np.abs(nz4), axis=1, keepdims=True) / (np.sum(nz4 != 0, axis=1, keepdims=True) + 1e-6)
    Wq = (np.sign(nz4) * s_nz4).reshape(H, D)
    report("4:8 Sparse 1-bit g128 (FIXED PACK)", 31/24 + 16/128, Wq)

    # 12. 5:8 Ternary-like (keep top-5 signs of 8, C(8,5)*32=1792 < 2048=2^11 => 1.375 bpw)
    # 13. Fast Walsh-Hadamard Transform (FWHT) + 1-bit sign g128 (QuIP# / QTIP spirit!)
    #     Block size 128 Hadamard (exact orthogonal rotation, zero extra storage!)
    def fwht_128(x):
        a = x.copy()
        h = 1
        while h < 128:
            a = a.reshape(-1, 128 // (2 * h), 2, h)
            u = a[:, :, 0, :].copy()
            v = a[:, :, 1, :].copy()
            a[:, :, 0, :] = u + v
            a[:, :, 1, :] = u - v
            h *= 2
        return a.reshape(-1, 128) / math.sqrt(128.0)

    # Random sign flip (fixed deterministic seed, 0 storage) + FWHT128
    rs = rng.choice([-1.0, 1.0], size=(1, 128)).astype(np.float32)
    gw = fwht_128(g * rs)
    sw = np.mean(np.abs(gw), axis=1, keepdims=True)
    # Quantize in rotated domain with 1-bit sign g128
    gqw = np.where(gw >= 0, sw, -sw)
    Wq = (fwht_128(gqw) * rs).reshape(H, D)
    report("FWHT-128 + 1-bit sign g128", 1.0 + 16/128, Wq)

    # 14. FWHT-128 + 2:4 Sparse 1-bit g128!
    gw4 = gw.reshape(-1, 4)
    idx2 = np.argpartition(np.abs(gw4), 2, axis=1)[:, 2:]
    m2 = np.zeros_like(gw4, dtype=np.float32)
    m2[np.arange(gw4.shape[0])[:, None], idx2] = 1.0
    gnz = (gw4 * m2).reshape(-1, 128)
    snz = np.sum(np.abs(gnz), axis=1, keepdims=True) / (np.sum(gnz != 0, axis=1, keepdims=True) + 1e-6)
    gqw = np.sign(gnz) * snz
    Wq = (fwht_128(gqw) * rs).reshape(H, D)
    report("FWHT-128 + 2:4 Sparse 1-bit g128", 14/12 + 16/128, Wq)

    # 15. BTC-LLM / Vector Quantization: 8-weight ternary codebook of size 256 (8 bits / 8w = 1.00 bpw!)
    #     Fast k-means sample on 65,536 vectors -> exact codebook cost negligible (256 * 8 * 2B = 4 KiB!)
    vec = wf.reshape(-1, 8)
    vs = np.mean(np.abs(vec), axis=1, keepdims=True)
    vn = vec / (vs + 1e-6)
    samp = vn[rng.choice(vn.shape[0], min(65536, vn.shape[0]), replace=False)]
    # 10 iters k-means for K=256 (1.00 bpw index + 0.125 g128 scale)
    cb = samp[rng.choice(samp.shape[0], 256, replace=False)].copy()
    for _ in range(8):
        # assign on subset for speed
        sub = samp[:16384]
        d2 = np.sum(sub**2, axis=1, keepdims=True) - 2.0 * (sub @ cb.T) + np.sum(cb**2, axis=1)
        idx = np.argmin(d2, axis=1)
        for k in range(256):
            mk = (idx == k)
            if np.any(mk): cb[k] = sub[mk].mean(axis=0)
    # Apply to full matrix in chunks
    Wq_v = np.empty_like(vec)
    cb_norm2 = np.sum(cb**2, axis=1)
    for st in range(0, vec.shape[0], 131072):
        en = min(st + 131072, vec.shape[0])
        sub = vec[st:en]
        # cosine / L2 best centroid with optimal scalar per vector
        dots = sub @ cb.T
        best = np.argmax(dots / (np.sqrt(cb_norm2) + 1e-6), axis=1)
        c_sel = cb[best]
        # g128 scale later: per-vector normalized first
        Wq_v[st:en] = c_sel * (np.sum(sub * c_sel, axis=1, keepdims=True) / (cb_norm2[best][:, None] + 1e-6))
    # Now replace per-vector scale with true g128 scale (so bpw is genuinely 1.125!)
    # Re-project using unit-norm cb and single g128 dot-product scale
    cb_u = cb / (np.linalg.norm(cb, axis=1, keepdims=True) + 1e-6)
    Wq_u = np.empty_like(vec)
    for st in range(0, vec.shape[0], 131072):
        en = min(st + 131072, vec.shape[0])
        sub = vec[st:en]
        best = np.argmax(sub @ cb_u.T, axis=1)
        Wq_u[st:en] = cb_u[best]
    ug = Wq_u.reshape(-1, 128)
    sg = np.sum(g * ug, axis=1, keepdims=True) / (np.sum(ug * ug, axis=1, keepdims=True) + 1e-6)
    Wq = (ug * sg).reshape(H, D)
    report("VQ-8d K=256 (1.00b idx) + g128 sc", 1.0 + 16/128, Wq)

    # 16. VQ-8d K=512 (9 bits / 8w = 1.125 bpw + 0.125 g128 = 1.250 bpw!)
    cb5 = samp[rng.choice(samp.shape[0], 512, replace=False)].copy()
    for _ in range(8):
        sub = samp[:16384]
        d2 = np.sum(sub**2, axis=1, keepdims=True) - 2.0 * (sub @ cb5.T) + np.sum(cb5**2, axis=1)
        idx = np.argmin(d2, axis=1)
        for k in range(512):
            mk = (idx == k)
            if np.any(mk): cb5[k] = sub[mk].mean(axis=0)
    cb5_u = cb5 / (np.linalg.norm(cb5, axis=1, keepdims=True) + 1e-6)
    Wq_u5 = np.empty_like(vec)
    for st in range(0, vec.shape[0], 131072):
        en = min(st + 131072, vec.shape[0])
        sub = vec[st:en]
        best = np.argmax(sub @ cb5_u.T, axis=1)
        Wq_u5[st:en] = cb5_u[best]
    ug5 = Wq_u5.reshape(-1, 128)
    sg5 = np.sum(g * ug5, axis=1, keepdims=True) / (np.sum(ug5 * ug5, axis=1, keepdims=True) + 1e-6)
    Wq = (ug5 * sg5).reshape(H, D)
    report("VQ-8d K=512 (1.125b idx) + g128 sc", 1.125 + 16/128, Wq)

    # 17. VQ-8d K=256 + g32 scale (1.00 + 0.50 = 1.50 bpw)
    ug32 = Wq_u.reshape(-1, 32)
    sg32 = np.sum(g32 * ug32, axis=1, keepdims=True) / (np.sum(ug32 * ug32, axis=1, keepdims=True) + 1e-6)
    Wq = (ug32 * sg32).reshape(H, D)
    report("VQ-8d K=256 (1.00b idx) + g32 sc", 1.0 + 16/32, Wq)

    # 18. FWHT-128 + VQ-8d K=256 + g128 scale (QTIP/QuIP# style!)
    gwf = fwht_128(g * rs).reshape(-1, 8)
    sw_s = np.mean(np.abs(gwf), axis=1, keepdims=True)
    wn = gwf / (sw_s + 1e-6)
    wsamp = wn[rng.choice(wn.shape[0], min(32768, wn.shape[0]), replace=False)]
    cbw = wsamp[rng.choice(wsamp.shape[0], 256, replace=False)].copy()
    for _ in range(8):
        sub = wsamp[:16384]
        d2 = np.sum(sub**2, axis=1, keepdims=True) - 2.0 * (sub @ cbw.T) + np.sum(cbw**2, axis=1)
        idx = np.argmin(d2, axis=1)
        for k in range(256):
            mk = (idx == k)
            if np.any(mk): cbw[k] = sub[mk].mean(axis=0)
    cbw_u = cbw / (np.linalg.norm(cbw, axis=1, keepdims=True) + 1e-6)
    Wq_uw = np.empty_like(gwf)
    for st in range(0, gwf.shape[0], 131072):
        en = min(st + 131072, gwf.shape[0])
        sub = gwf[st:en]
        best = np.argmax(sub @ cbw_u.T, axis=1)
        Wq_uw[st:en] = cbw_u[best]
    ugw = Wq_uw.reshape(-1, 128)
    sgw = np.sum(gw * ugw, axis=1, keepdims=True) / (np.sum(ugw * ugw, axis=1, keepdims=True) + 1e-6)
    Wq = (fwht_128(ugw * sgw) * rs).reshape(H, D)
    report("FWHT-128 + VQ-8d K=256 + g128 sc", 1.0 + 16/128, Wq)

if __name__ == "__main__":
    raw1, W1, t1, n1 = load_expert("blk.10.ffn_gate_exps.weight", 0)
    run_suite("blk.10.ffn_gate_exps[0]", raw1, W1, t1, n1)
    raw2, W2, t2, n2 = load_expert("blk.33.ffn_gate_exps.weight", 0)
    run_suite("blk.33.ffn_gate_exps[0]", raw2, W2, t2, n2)
