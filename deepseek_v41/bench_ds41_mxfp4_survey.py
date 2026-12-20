#!/usr/bin/env python3
"""
Direct-from-MXFP4 (true original DeepSeek-V4.1-Flash-1214 weights on Expansion)
compression survey: compares 15+ slightly-lossy algorithms AND Unsloth UD-IQ1_S
directly against the pristine native MXFP4 (E2M1 + F8_E8M0 block-32) weights!
"""
import json, math, os, struct, sys
import numpy as np

sys.path.insert(0, "/home/ruti/dev/maxmod")
from bench_ds41_quant_survey import load_expert

BASE = "/media/ruti/Expansion/models/deepseek-ai/DeepSeek-V4.1-Flash-1214"

# Exact IEEE/OCP FP4 E2M1 lookup table (4-bit nibble 0..15)
FP4_E2M1 = np.array([
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)

def load_mxfp4_expert(shard_file, layer_idx, exp_id=0, which="w1"):
    path = os.path.join(BASE, shard_file)
    wkey = f"layers.{layer_idx}.ffn.experts.{exp_id}.{which}.weight"
    skey = f"layers.{layer_idx}.ffn.experts.{exp_id}.{which}.scale"
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base_off = 8 + hlen
        wi = hdr[wkey]
        si = hdr[skey]
        f.seek(base_off + wi["data_offsets"][0])
        w_raw = np.frombuffer(f.read(wi["data_offsets"][1] - wi["data_offsets"][0]), dtype=np.uint8)
        f.seek(base_off + si["data_offsets"][0])
        s_raw = np.frombuffer(f.read(si["data_offsets"][1] - si["data_offsets"][0]), dtype=np.uint8)

    # Check shape & unpack
    H, W2 = wi["shape"]
    W = W2 * 2
    # Low nibble = even col, high nibble = odd col (OCP MXFP4 standard)
    lo = FP4_E2M1[w_raw & 0x0F]
    hi = FP4_E2M1[(w_raw >> 4) & 0x0F]
    vals = np.empty((H, W), dtype=np.float32)
    vals[:, 0::2] = lo.reshape(H, W2)
    vals[:, 1::2] = hi.reshape(H, W2)

    # E8M0 scale: 2^(e - 127) per 32 elements along dim 1
    sc_exp = s_raw.astype(np.int32) - 127
    sc = np.ldexp(np.ones_like(sc_exp, dtype=np.float32), sc_exp).reshape(si["shape"])
    # Broadcast [H, W/32] -> [H, W]
    sc_full = np.repeat(sc, 32, axis=1)
    return vals * sc_full, wi, si

def metrics(W, Wq, X):
    diff = W - Wq
    nw = float(np.linalg.norm(W)) + 1e-30
    nq = float(np.linalg.norm(Wq)) + 1e-30
    rel = float(np.linalg.norm(diff) / nw)
    cos = float(np.sum(W * Wq) / (nw * nq))
    Y = W @ X
    Yq = Wq @ X
    ny = float(np.linalg.norm(Y)) + 1e-30
    nyq = float(np.linalg.norm(Yq)) + 1e-30
    act_l2 = float(np.linalg.norm(Y - Yq) / ny)
    act_c = float(np.sum(Y * Yq) / (ny * nyq))
    return rel, cos, act_l2, act_c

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

def shannon_entropy_trits(t):
    _, cnts = np.unique(t, return_counts=True)
    p = cnts / t.size
    return float(-np.sum(p * np.log2(p + 1e-30)))

def run_layer(label, shard_file, layer_idx, gguf_name):
    W, wi, si = load_mxfp4_expert(shard_file, layer_idx, 0, "w1")
    _, W_gguf, tt, nb02 = load_expert(gguf_name, 0)
    H, D = W.shape
    N = W.size
    rng = np.random.default_rng(42)
    X = rng.standard_normal((D, 8)).astype(np.float32)

    # Sanity-check nibble order (low/high vs swapped) against Unsloth UD-IQ1_S!
    cos_a = float(np.sum(W * W_gguf) / (np.linalg.norm(W) * np.linalg.norm(W_gguf) + 1e-30))
    W_swap = W.copy()
    W_swap[:, 0::2], W_swap[:, 1::2] = W[:, 1::2], W[:, 0::2]
    cos_b = float(np.sum(W_swap * W_gguf) / (np.linalg.norm(W_swap) * np.linalg.norm(W_gguf) + 1e-30))
    print(f"\n=== {label} (MXFP4 {wi['shape']} -> {H}x{D}, exact zeros={(W==0).mean()*100:.1f}%) ===")
    print(f"    Nibble check vs UD-IQ1_S: standard cos={cos_a:.4f}, swapped cos={cos_b:.4f}")
    if cos_b > cos_a + 0.1:
        W = W_swap
        print("    -> using swapped nibble order!")

    print(f"{'Scheme (all scored vs true MXFP4!)':<40} {'bpw':>6} {'MiB':>6} {'rel_l2':>7} {'cos':>7} {'act_l2':>7} {'act_c':>7}")
    print("-" * 86)

    def rep(name, bpw, Wq):
        r, c, al, ac = metrics(W, Wq, X)
        mib = (bpw * N / 8) / 1048576
        print(f"{name:<40} {bpw:6.3f} {mib:6.3f} {r:7.4f} {c:7.4f} {al:7.4f} {ac:7.4f}")

    rep("MXFP4 original (ground truth)", 4.250, W)
    gguf_bpw = nb02 * 8 / N
    rep(f"Unsloth UD-IQ1_S ({'IQ1_S' if tt==19 else 'IQ2_XXS'})", gguf_bpw, W_gguf)

    wf = W.reshape(-1)
    g = wf.reshape(-1, 128)
    s = np.mean(np.abs(g), axis=1, keepdims=True)
    alt = np.tile(np.array([1.0, -1.0], dtype=np.float32), N // 2).reshape(-1, 128)
    sgn = np.where(g > 0, 1.0, np.where(g < 0, -1.0, alt))

    # 1. Direct 1-bit sign g128
    rep("Direct 1-bit sign g128", 1.125, (sgn * s).reshape(H, D))

    # 2. Direct BiLLM-1% salient + 1-bit g128
    abs_g = np.abs(g)
    sal = abs_g >= np.quantile(abs_g, 0.99, axis=1, keepdims=True)
    bs = np.sum(np.where(~sal, abs_g, 0.0), axis=1, keepdims=True) / (np.sum(~sal, axis=1, keepdims=True) + 1e-6)
    rep("Direct BiLLM-1% salient + 1-bit g128", 1.125 + 0.24, np.where(sal, g, sgn * bs).reshape(H, D))

    # 3. Direct 2:4 & 3:8 & 4:8 Sparse 1-bit g128
    g4 = wf.reshape(-1, 4)
    i2 = np.argpartition(np.abs(g4), 2, axis=1)[:, 2:]
    m2 = np.zeros_like(g4); m2[np.arange(g4.shape[0])[:, None], i2] = 1.0
    nz2 = (g4 * m2).reshape(-1, 128)
    s2 = np.sum(np.abs(nz2), axis=1, keepdims=True) / (np.sum(nz2 != 0, axis=1, keepdims=True) + 1e-6)
    rep("Direct 2:4 Sparse 1-bit g128 (FIXED)", 14/12 + 0.125, (np.sign(nz2) * s2).reshape(H, D))

    g8 = wf.reshape(-1, 8)
    i3 = np.argpartition(np.abs(g8), 5, axis=1)[:, 5:]
    m3 = np.zeros_like(g8); m3[np.arange(g8.shape[0])[:, None], i3] = 1.0
    nz3 = (g8 * m3).reshape(-1, 128)
    s3 = np.sum(np.abs(nz3), axis=1, keepdims=True) / (np.sum(nz3 != 0, axis=1, keepdims=True) + 1e-6)
    rep("Direct 3:8 Sparse 1-bit g128 (FIXED)", 9/8 + 0.125, (np.sign(nz3) * s3).reshape(H, D))

    i4 = np.argpartition(np.abs(g8), 4, axis=1)[:, 4:]
    m4 = np.zeros_like(g8); m4[np.arange(g8.shape[0])[:, None], i4] = 1.0
    nz4 = (g8 * m4).reshape(-1, 128)
    s4 = np.sum(np.abs(nz4), axis=1, keepdims=True) / (np.sum(nz4 != 0, axis=1, keepdims=True) + 1e-6)
    rep("Direct 4:8 Sparse 1-bit g128 (FIXED)", 31/24 + 0.125, (np.sign(nz4) * s4).reshape(H, D))

    # 4. Optimal Ternary g128 (sweep threshold alpha * mean(|w|))
    for alpha in (0.50, 0.70, 0.90):
        thr = alpha * s
        t = np.where(np.abs(g) >= thr, np.sign(g), 0.0)
        sc_t = np.sum(g * t, axis=1, keepdims=True) / (np.sum(np.abs(t), axis=1, keepdims=True) + 1e-6)
        ent = shannon_entropy_trits(t)
        zpct = float((t == 0).mean() * 100)
        rep(f"Direct Ternary g128 (z={zpct:.0f}%, entropy)", ent + 0.125, (t * sc_t).reshape(H, D))

    # 5. FWHT-128 + 1-bit & Ternary & 2:4 (QuIP# / QTIP spirit)
    rs = rng.choice([-1.0, 1.0], size=(1, 128)).astype(np.float32)
    gw = fwht_128(g * rs)
    sw = np.mean(np.abs(gw), axis=1, keepdims=True)
    rep("FWHT-128 + 1-bit sign g128", 1.125, (fwht_128(np.where(gw >= 0, sw, -sw)) * rs).reshape(H, D))

    tw = np.where(np.abs(gw) >= 0.70 * sw, np.sign(gw), 0.0)
    sc_tw = np.sum(gw * tw, axis=1, keepdims=True) / (np.sum(np.abs(tw), axis=1, keepdims=True) + 1e-6)
    ent_tw = shannon_entropy_trits(tw)
    rep(f"FWHT-128 + Ternary g128 (z={(tw==0).mean()*100:.0f}%, ent)", ent_tw + 0.125, (fwht_128(tw * sc_tw) * rs).reshape(H, D))

    # 6. Direct VQ-8d K=256 / K=512 + g128 (BTC-LLM / AQLM style)
    def run_vq(name_vq, mat, K, bpw_idx, rotated=False):
        vec = mat.reshape(-1, 8)
        vs = np.mean(np.abs(vec), axis=1, keepdims=True)
        vn = vec / (vs + 1e-6)
        samp = vn[rng.choice(vn.shape[0], min(32768, vn.shape[0]), replace=False)]
        cb = samp[rng.choice(samp.shape[0], K, replace=False)].copy()
        for _ in range(8):
            sub = samp[:16384]
            d2 = np.sum(sub**2, axis=1, keepdims=True) - 2.0 * (sub @ cb.T) + np.sum(cb**2, axis=1)
            idx = np.argmin(d2, axis=1)
            for k in range(K):
                mk = (idx == k)
                if np.any(mk): cb[k] = sub[mk].mean(axis=0)
        cb_u = cb / (np.linalg.norm(cb, axis=1, keepdims=True) + 1e-6)
        Wq_u = np.empty_like(vec)
        for st in range(0, vec.shape[0], 131072):
            en = min(st + 131072, vec.shape[0])
            sub = vec[st:en]
            best = np.argmax(sub @ cb_u.T, axis=1)
            Wq_u[st:en] = cb_u[best]
        ug = Wq_u.reshape(-1, 128)
        sg = np.sum(mat * ug, axis=1, keepdims=True) / (np.sum(ug * ug, axis=1, keepdims=True) + 1e-6)
        out = ug * sg
        if rotated: out = fwht_128(out) * rs
        rep(name_vq, bpw_idx + 0.125, out.reshape(H, D))

    run_vq("Direct VQ-8d K=256 + g128", g, 256, 1.000, False)
    run_vq("Direct VQ-8d K=512 + g128", g, 512, 1.125, False)
    run_vq("FWHT-128 + VQ-8d K=256 + g128", gw, 256, 1.000, True)
    run_vq("FWHT-128 + VQ-8d K=512 + g128", gw, 512, 1.125, True)

if __name__ == "__main__":
    run_layer("blk.8.ffn_gate_exps[0] (IQ1_S layer)", "model-00011-of-00048.safetensors", 8, "blk.8.ffn_gate_exps.weight")
    run_layer("blk.33.ffn_gate_exps[0] (IQ2_XXS layer)", "model-00036-of-00048.safetensors", 33, "blk.33.ffn_gate_exps.weight")
