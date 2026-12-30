"""De-Smear / De-Rope: latent-space temporal repair for MiniMax H3.

Temporal-only native adaptation of HyRo34's
``Minimax-H3-Temporal-Latent-Upscaler`` for H3-TED.

Drop-in temporal latent upscaler checkpoints (V1, V2, V3-A, experimental V3-B,
or compatible later releases; CC BY-NC 4.0, by BobMcoy, built on George0667's
MiniMax_Temporal_Upscaler) live in ``ComfyUI/models/h3_temporal_models/``.
The architecture flags are auto-detected from the checkpoint's safetensors
metadata / state-dict keys, so selecting another drop-in version requires no
code changes.  This module:

* detects fast-motion 17-frame H3 blocks directly in the 24-channel video latent;
* expands only those blocks in time (adaptive 1x/2x/3x/4x, or a uniform mode);
* stretches Pass-1 audio onto the dilated clock and remaps keyframes/refs;
* crops Pass 2 to the active motion window (+ 17-frame handles);
* runs a short low-sigma repair pass with the H3 model and merges it back;
* decodes the repaired latent on the hold map to recover the original 24 fps clock.

No pixel-space roundtrip is used for motion detection or repair.  Spatial
upscaling is intentionally out of scope here (the pack already has RelayHires /
ResCascade); the temporal repair runs at spatial scale 1.0 and composes with
those passes.

Architecture and sampling recipe adapted from the companion pack by HyRo34
(Minimax-H3-Temporal-Latent-Upscaler, v3.0.0; V3-A/V3-B modules ported alongside
the V1/V2 paths, all auto-detected from the checkpoint).  The base resizer backbone
(MiniMaxH3LatentUpscaler) is ComfyUI core's
comfy.ldm.minimax.latent_upscaler; the LBH spatial backbone is not used here.
"""
from __future__ import annotations

import bisect
import json
import logging
import math
import os
import sys
from itertools import accumulate
from pathlib import Path

import folder_paths
import torch
import torch.nn.functional as F
from torch import nn

from comfy import model_management
import comfy.model_patcher
import comfy.nested_tensor
from comfy.nested_tensor import NestedTensor
import comfy.ops
import comfy.storage
import comfy.utils
from comfy.ldm.minimax.latent_upscaler import (
    MiniMaxH3LatentUpscaler,
    ResBlockEmb3D,
    clip_stats,
    conv3d_cl,
    norm_silu,
    slabs,
)
from comfy.ldm.minimax.vae import LATENTS_MEAN, LATENTS_STD

log = logging.getLogger("H3-TED")

# Copied upstream helpers refer to _timeline.<helper>; keep that namespace local.
_timeline = sys.modules[__name__]

TEMPORAL_MODELS_DIR = "h3_temporal_models"
_MOTION_MODES_4X = (
    "auto adaptive 4x (1x/2x/3x/4x)", "auto adaptive 4x",
    "auto_adaptive_4x (1x/2x/3x/4x)", "auto_adaptive_4x",
)
_MOTION_MODES_3X = (
    "auto adaptive 3x (1x/2x/3x)", "auto adaptive 3x",
    "auto_adaptive (1x/2x/3x)", "auto_adaptive_3x",
)


# ---------------------------------------------------------------------------
# Model selector helpers (models/h3_temporal_models/*.safetensors)
# ---------------------------------------------------------------------------
def temporal_models_dir():
    return Path(folder_paths.models_dir) / TEMPORAL_MODELS_DIR


def list_temporal_models():
    """Relative names of .safetensors files under models/h3_temporal_models."""
    base = temporal_models_dir()
    if not base.is_dir():
        return []
    out = []
    try:
        for p in base.rglob("*.safetensors"):
            if p.is_file():
                out.append(p.relative_to(base).as_posix())
    except OSError:
        return []
    return sorted(set(out))


def pick_default_temporal_model(models=None):
    names = list_temporal_models() if models is None else list(models)
    if not names:
        return "none"
    for preferred in (
        "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors",
        "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors",
        "minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors",
    ):
        if preferred in names:
            return preferred
    desmear = sorted((m for m in names if "desmear" in m.lower()), reverse=True)
    if desmear:
        return desmear[0]
    if "h3_temporal_v2_bf16.safetensors" in names:
        return "h3_temporal_v2_bf16.safetensors"
    return names[0]


def resolve_temporal_checkpoint(name):
    """Resolve a selector value to an absolute path, guarding the model folder."""
    if not name or str(name).strip().lower() == "none":
        return None
    base = temporal_models_dir().resolve()
    raw = Path(str(name))
    if raw.is_absolute():
        try:
            cand = raw.resolve()
            if cand.is_file() and base in cand.parents:
                return str(cand)
        except OSError:
            pass
    try:
        cand = (base / raw).resolve()
        if cand.is_file() and base in cand.parents:
            return str(cand)
    except OSError:
        pass
    return None


# ---------------------------------------------------------------------------
# H3 17k+5 timeline helpers (from the companion pack's timeline.py)
# ---------------------------------------------------------------------------
LEGAL_STEP = 17
AUDIO_LATENT_FPS = 40.0


def _tok_start_frame(token_idx):
    group, offset = divmod(token_idx, 5)
    return group * LEGAL_STEP + (0 if offset == 0 else 4 * (offset - 1) + 1)


def _token_frame_spans(t_lat):
    return [(_tok_start_frame(t), _tok_start_frame(t + 1) - 1) for t in range(t_lat)]


def _token_centers(t_lat):
    return [(first + last) / 2.0 for first, last in _token_frame_spans(t_lat)]


def _legal_ceil(frames):
    k = max(2, -(-(int(frames) - 5) // LEGAL_STEP))
    return LEGAL_STEP * k + 5


def _snap_holds(holds):
    snapped = [int(h) for h in holds]
    snapped[-1] += _legal_ceil(sum(snapped)) - sum(snapped)
    return snapped


def _audio_latent_t(frames):
    try:
        from comfy_extras.nodes_minimax_h3 import temporal_shape
        return int(temporal_shape(frames)[2])
    except Exception:
        return int(round(frames / 24.0 * AUDIO_LATENT_FPS))


def _index_runs(indices):
    if not indices:
        return "none"
    out, start, prev = [], indices[0], indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
            continue
        out.append(f"{start}-{prev}" if prev > start else f"{start}")
        start = prev = idx
    out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(out)


def temporal_insert_map(holds):
    holds = _snap_holds(holds)
    n_base = len(holds)
    if (n_base - 5) % LEGAL_STEP != 0 or n_base < 5:
        raise ValueError(
            f"Base clip has {n_base} frames, which is not on MiniMax H3's legal "
            "17k+5 frame grid."
        )
    dilated = sum(holds)
    frame_map = [frame_idx for frame_idx, hold in enumerate(holds) for _ in range(hold)]
    t_base = (n_base - 5) // LEGAL_STEP * 5 + 2
    t_dil = (dilated - 5) // LEGAL_STEP * 5 + 2
    base_centers = _token_centers(t_base)
    plan = []
    for first, last in _token_frame_spans(t_dil):
        covered = frame_map[first:last + 1]
        target_t = sum(covered) / float(len(covered))
        pos = bisect.bisect_left(base_centers, target_t)
        if pos < len(base_centers) and base_centers[pos] == target_t:
            plan.append((target_t, pos, pos, 0.0, pos))
        elif pos <= 0:
            plan.append((target_t, 0, 0, 0.0, 0))
        elif pos >= len(base_centers):
            last_tok = len(base_centers) - 1
            plan.append((target_t, last_tok, last_tok, 0.0, last_tok))
        else:
            weight = (target_t - base_centers[pos - 1]) / (base_centers[pos] - base_centers[pos - 1])
            plan.append((target_t, pos - 1, pos, weight, -1))
    return holds, dilated, t_base, t_dil, plan


def temporal_insert_fill(video, plan, t_dil):
    out_v = torch.empty(
        video.shape[0], video.shape[1], t_dil, video.shape[3], video.shape[4],
        device=video.device, dtype=video.dtype,
    )
    copied, inserted = [], []
    for dst_tok, (_t, lo, hi, weight, exact) in enumerate(plan):
        if exact >= 0:
            out_v[:, :, dst_tok] = video[:, :, exact]
            copied.append(dst_tok)
        else:
            inserted.append(dst_tok)
            out_v[:, :, dst_tok] = (
                (1.0 - weight) * video[:, :, lo].float() + weight * video[:, :, hi].float()
            ).to(video.dtype)
    return out_v, copied, inserted


def insert_temporal_latent(samples, hold_map_json):
    parsed = json.loads(hold_map_json)
    holds_in = list(parsed["holds"])
    raw = samples["samples"]
    nested = bool(getattr(raw, "is_nested", False) and hasattr(raw, "unbind"))
    parts = list(raw.unbind()) if nested else [raw]
    video = parts[0]
    audio_in = parts[1] if len(parts) > 1 else None
    if "world_len" in parsed and int(parsed["world_len"]) != len(holds_in):
        raise ValueError(
            f"Hold map declares world_len={parsed['world_len']} but carries "
            f"{len(holds_in)} holds."
        )
    holds, dilated, t_base, t_dil, plan = temporal_insert_map(holds_in)
    if video.shape[2] != t_base:
        raise ValueError(
            f"Latent has {video.shape[2]} video tokens; expected {t_base} for a "
            f"{len(holds)}-frame clip."
        )
    out_v, copied, inserted = temporal_insert_fill(video, plan, t_dil)
    mask_v = torch.zeros(video.shape[0], 1, t_dil, video.shape[3], video.shape[4],
                         device=video.device, dtype=video.dtype)
    for tok in inserted:
        mask_v[:, :, tok] = 1.0
    if audio_in is None:
        audio = torch.zeros(
            video.shape[0], 32, 2, _audio_latent_t(dilated),
            device=video.device, dtype=video.dtype,
        )
    else:
        audio = audio_in
    mask_a = torch.ones_like(audio)
    out = dict(samples)
    out["samples"] = NestedTensor((out_v, audio))
    nm = NestedTensor((mask_v.contiguous(), mask_a))
    out["noise_mask"] = nm
    starts = [f for f, h in enumerate(holds) if h > 1 and (f == 0 or holds[f - 1] <= 1)]
    off_phase = [f for f in starts if f % LEGAL_STEP]
    report_lines = [
        f"Temporal timeline: world {len(holds)}f -> dilated {dilated}f, t_lat "
        f"{t_base} -> {t_dil} tokens (+{t_dil - t_base}); latent {video.shape[3]}x{video.shape[4]}.",
        f"copied verbatim (mask 0): {len(copied)} tokens [{_index_runs(copied)}]",
        f"inserted (mask 1): {len(inserted)} tokens [{_index_runs(inserted)}]",
        (f"Hold spans start at [{_index_runs(starts)}] (17-frame phase aligned)."
         if not off_phase else f"Hold spans start off 17-frame phase at {off_phase}."),
    ]
    used = json.dumps({"holds": holds, "world_len": len(holds)})
    return out, {"samples": nm}, used, "\n".join(report_lines)


# ---------------------------------------------------------------------------
# Resizer architecture / loader (from the companion pack's temporal_checkpoint.py)
# ---------------------------------------------------------------------------
_RESIZER_CACHE = {}
_MAX_CACHED_RESIZERS = 2


def _compute_in_phase_features(t_in, device, dtype):
    idx = torch.arange(t_in, device=device)
    mod5 = idx % 5
    oh = F.one_hot(mod5, 5).float()
    is_single = (mod5 == 0).float()[:, None]
    ang = (2.0 * math.pi / 5.0) * mod5.float()[:, None]
    return torch.cat((oh, is_single, torch.sin(ang), torch.cos(ang)), dim=1).to(dtype)


def _compute_out_phase_features(source_times, target_times, device, dtype):
    src_t = torch.as_tensor(source_times, dtype=torch.float64, device=device)
    dst_t = torch.as_tensor(target_times, dtype=torch.float64, device=device).clamp(src_t[0], src_t[-1])
    hi = torch.searchsorted(src_t, dst_t, right=True).clamp(1, src_t.numel() - 1)
    lo = hi - 1
    span = (src_t[hi] - src_t[lo]).clamp_min(1e-6)
    frac = ((dst_t - src_t[lo]) / span).float()[:, None]
    span_norm = (span / 4.0).float()[:, None]
    t_out = dst_t.numel()
    out_idx = torch.arange(t_out, device=device)
    out_oh = F.one_hot(out_idx % 5, 5).float()
    lo_oh = F.one_hot(lo % 5, 5).float()
    block_pos = torch.remainder(dst_t, 17.0).float()[:, None]
    harmonics = []
    for k in (1.0, 2.0, 4.0):
        a = (2.0 * math.pi * k / 17.0) * block_pos
        harmonics.extend((torch.sin(a), torch.cos(a)))
    sub4 = torch.remainder(block_pos - 1.0, 4.0) / 4.0
    sub4_ang = 2.0 * math.pi * sub4
    feats = torch.cat((out_oh, lo_oh, frac, span_norm, *harmonics, sub4,
                       torch.sin(sub4_ang), torch.cos(sub4_ang)), dim=1)
    return feats.to(dtype)


def _strip_prefix(sd):
    for key in ("state_dict", "model", "upscaler"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    for prefix in ("model.", "upscaler.", "module."):
        if any(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}
    return sd


def _resample_temporal(features, source_times, target_times):
    device = features.device
    src_t = torch.as_tensor(source_times, dtype=torch.float64)
    dst_t = torch.as_tensor(target_times, dtype=torch.float64).clamp(src_t[0], src_t[-1])
    hi = torch.searchsorted(src_t, dst_t, right=True).clamp(1, src_t.numel() - 1)
    lo = hi - 1
    fraction = ((dst_t - src_t[lo]) / (src_t[hi] - src_t[lo])).to(device=device, dtype=features.dtype)
    lo_dev = lo.to(device)
    hi_dev = hi.to(device)
    n, c, _, h, w = features.shape
    out_t = dst_t.numel()
    out = torch.empty((n, c, out_t, h, w), dtype=features.dtype, device=device,
                      memory_format=torch.channels_last_3d)
    for t0, t1, _, _ in slabs(out_t, 0):
        w_slab = fraction[t0:t1].view(1, 1, -1, 1, 1)
        out[:, :, t0:t1] = features.index_select(2, lo_dev[t0:t1]).lerp_(
            features.index_select(2, hi_dev[t0:t1]), w_slab
        )
    return out


def _fp32_group_norm(x, norm):
    w, b, offload_stream = comfy.ops.cast_bias_weight(norm, x, offloadable=True)
    try:
        return F.group_norm(
            x.float(), norm.num_groups,
            w.float() if w is not None else None,
            b.float() if b is not None else None,
            norm.eps,
        ).to(x.dtype)
    finally:
        comfy.ops.uncast_bias_weight(norm, w, b, offload_stream)


def _film_mod(emb_proj, out_emb, dtype):
    emb_out = emb_proj(F.silu(out_emb))
    if emb_out.shape[0] == 1:
        scale, shift = emb_out.view(1, -1, 1, 1, 1).chunk(2, dim=1)
    else:
        scale, shift = emb_out.transpose(0, 1).contiguous().view(1, -1, emb_out.shape[0], 1, 1).chunk(2, dim=1)
    return scale.to(dtype), shift.to(dtype)


class MotionWarpTemporalResampler(nn.Module):
    """V3-A: pure-PyTorch 2D motion-warped temporal resampler using slabbed F.grid_sample."""

    def __init__(self, channels=512, proj_ch=64, emb_dim=64, max_shift=8.0, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or nn
        self.max_shift = float(max_shift)
        self.norm = ops.GroupNorm(32, channels, eps=1e-6, dtype=dtype, device=device)
        self.feat_proj = ops.Conv3d(channels, proj_ch, 1, dtype=dtype, device=device)
        pair_ch = proj_ch * 3
        self.emb_proj = ops.Linear(emb_dim, pair_ch * 2, dtype=dtype, device=device)
        self.conv1 = ops.Conv3d(pair_ch, 96, (1, 3, 3), padding=(0, 1, 1), dtype=dtype, device=device)
        self.conv2 = ops.Conv3d(96, 64, (1, 3, 3), padding=(0, 1, 1), dtype=dtype, device=device)
        self.flow_head = ops.Conv3d(64, 5, (1, 3, 3), padding=(0, 1, 1), dtype=dtype, device=device)

    def forward(self, features, source_times, target_times, out_emb):
        device = features.device
        dtype = features.dtype
        b, c, _, h, w = features.shape
        src_t = torch.as_tensor(source_times, dtype=torch.float64)
        dst_t = torch.as_tensor(target_times, dtype=torch.float64).clamp(src_t[0], src_t[-1])
        hi = torch.searchsorted(src_t, dst_t, right=True).clamp(1, src_t.numel() - 1)
        lo = hi - 1
        fraction = ((dst_t - src_t[lo]) / (src_t[hi] - src_t[lo])).to(device=device, dtype=torch.float32)
        lo_dev = lo.to(device)
        hi_dev = hi.to(device)
        t_out = int(dst_t.numel())

        p_in = self.feat_proj(F.silu(_fp32_group_norm(features, self.norm)))
        scale_all, shift_all = _film_mod(self.emb_proj, out_emb, p_in.dtype)

        ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack((gx, gy), dim=-1).view(1, h, w, 2)
        sx = 2.0 / float(w)
        sy = 2.0 / float(h)

        out = torch.empty((b, c, t_out, h, w), dtype=dtype, device=device, memory_format=torch.channels_last_3d)
        for t0, t1, _, _ in slabs(t_out, 0):
            dt = t1 - t0
            lo_s, hi_s = lo_dev[t0:t1], hi_dev[t0:t1]
            p_lo = p_in.index_select(2, lo_s)
            p_hi = p_in.index_select(2, hi_s)
            pair = torch.cat((p_lo, p_hi, p_hi - p_lo), dim=1)
            sc = scale_all if scale_all.shape[2] == 1 else scale_all[:, :, t0:t1]
            sh = shift_all if shift_all.shape[2] == 1 else shift_all[:, :, t0:t1]
            pair = F.silu(pair * (1.0 + sc) + sh)
            flow = self.flow_head(F.silu(self.conv2(F.silu(self.conv1(pair))))).float()
            flow_hw = flow.permute(0, 2, 3, 4, 1).reshape(b * dt, h, w, 5)
            dx_lo = self.max_shift * torch.tanh(flow_hw[..., 0]) * sx
            dy_lo = self.max_shift * torch.tanh(flow_hw[..., 1]) * sy
            dx_hi = self.max_shift * torch.tanh(flow_hw[..., 2]) * sx
            dy_hi = self.max_shift * torch.tanh(flow_hw[..., 3]) * sy
            dg = 0.5 * torch.tanh(flow_hw[..., 4]).view(b, 1, dt, h, w)

            grid_lo = torch.stack((base_grid[..., 0] + dx_lo, base_grid[..., 1] + dy_lo), dim=-1)
            grid_hi = torch.stack((base_grid[..., 0] + dx_hi, base_grid[..., 1] + dy_hi), dim=-1)
            f_lo = features.index_select(2, lo_s).permute(0, 2, 1, 3, 4).reshape(b * dt, c, h, w).float()
            f_hi = features.index_select(2, hi_s).permute(0, 2, 1, 3, 4).reshape(b * dt, c, h, w).float()
            w_lo = F.grid_sample(f_lo, grid_lo, mode="bilinear", padding_mode="border", align_corners=False)
            w_hi = F.grid_sample(f_hi, grid_hi, mode="bilinear", padding_mode="border", align_corners=False)
            w_lo = w_lo.view(b, dt, c, h, w).permute(0, 2, 1, 3, 4)
            w_hi = w_hi.view(b, dt, c, h, w).permute(0, 2, 1, 3, 4)
            alpha = (fraction[t0:t1].view(1, 1, dt, 1, 1) + dg).clamp(0.0, 1.0)
            out[:, :, t0:t1] = torch.lerp(w_lo, w_hi, alpha).to(dtype)
        return out


class _Windowed3DAttentionExt(nn.Module):
    """V3-A: pure-PyTorch arbitrary-shape Windowed 3D Self-Attention (5x8x8 windows)."""

    def __init__(self, channels=512, dim=192, heads=6, emb_dim=64, window=(5, 8, 8),
                 dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or nn
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.window = window
        self.norm = ops.GroupNorm(32, channels, eps=1e-6, dtype=dtype, device=device)
        self.in_proj = ops.Conv3d(channels, dim, 1, dtype=dtype, device=device)
        self.qkv = ops.Linear(dim, dim * 3, dtype=dtype, device=device)
        self.proj = ops.Linear(dim, dim, dtype=dtype, device=device)
        self.emb_proj = ops.Linear(emb_dim, dim * 2, dtype=dtype, device=device)
        self.out_proj = ops.Conv3d(dim, channels, 1, dtype=dtype, device=device)
        wt, wh, ww = window
        self.pos_emb = nn.Parameter(torch.empty(1, wt * wh * ww, dim, dtype=dtype, device=device))

    def forward(self, x, out_emb):
        b, _, t, h, w = x.shape
        wt, wh, ww = self.window
        pt = (wt - (t % wt)) % wt
        ph = (wh - (h % wh)) % wh
        pw = (ww - (w % ww)) % ww
        f = self.in_proj(F.silu(_fp32_group_norm(x, self.norm)))
        if pt or ph or pw:
            f = F.pad(f, (0, pw, 0, ph, 0, pt))
        tp, hp, wp = t + pt, h + ph, w + pw
        nt, nh, nw = tp // wt, hp // wh, wp // ww
        n_win = nt * nh * nw
        win_len = wt * wh * ww
        fw = f.view(b, self.dim, nt, wt, nh, wh, nw, ww)
        fw = fw.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous().view(b * n_win, win_len, self.dim)
        fw = fw + comfy.ops.cast_to_input(self.pos_emb, fw)
        qkv = self.qkv(fw).view(b * n_win, win_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = None
        if pt or ph or pw:
            valid = torch.zeros((1, tp, hp, wp), device=x.device, dtype=torch.bool)
            valid[:, :t, :h, :w] = True
            vw = valid.view(1, nt, wt, nh, wh, nw, ww).permute(0, 1, 3, 5, 2, 4, 6).contiguous().view(n_win, win_len)
            if b > 1:
                vw = vw.repeat(b, 1)
            attn_mask = vw[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.proj(out.transpose(1, 2).contiguous().view(b * n_win, win_len, self.dim))
        out = out.view(b, nt, nh, nw, wt, wh, ww, self.dim).permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        out = out.view(b, self.dim, tp, hp, wp)
        if pt or ph or pw:
            out = out[:, :, :t, :h, :w]
        scale, shift = _film_mod(self.emb_proj, out_emb, out.dtype)
        out = F.silu(out * (1.0 + scale) + shift)
        return x + self.out_proj(out)


class _MultiScalePyramidExt(nn.Module):
    """V3: pure-PyTorch multi-scale spatial-temporal dilation pyramid."""

    def __init__(self, channels=512, mid_ch=128, emb_dim=64, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or nn
        self.norm = ops.GroupNorm(32, channels, eps=1e-6, dtype=dtype, device=device)
        self.in_proj = ops.Conv3d(channels, mid_ch, 1, dtype=dtype, device=device)
        self.dw_s2 = ops.Conv3d(mid_ch, mid_ch, 3, padding=(1, 2, 2), dilation=(1, 2, 2), groups=mid_ch, dtype=dtype, device=device)
        self.dw_t2s2 = ops.Conv3d(mid_ch, mid_ch, 3, padding=(2, 2, 2), dilation=(2, 2, 2), groups=mid_ch, dtype=dtype, device=device)
        self.dw_s4 = ops.Conv3d(mid_ch, mid_ch, 3, padding=(1, 4, 4), dilation=(1, 4, 4), groups=mid_ch, dtype=dtype, device=device)
        self.fuse = ops.Conv3d(mid_ch * 3, mid_ch, 1, dtype=dtype, device=device)
        self.emb_proj = ops.Linear(emb_dim, mid_ch * 2, dtype=dtype, device=device)
        self.out_proj = ops.Conv3d(mid_ch, channels, 1, dtype=dtype, device=device)

    def forward(self, x, out_emb):
        h = self.in_proj(F.silu(_fp32_group_norm(x, self.norm)))
        f = self.fuse(torch.cat((self.dw_s2(h), self.dw_t2s2(h), self.dw_s4(h)), dim=1))
        scale, shift = _film_mod(self.emb_proj, out_emb, f.dtype)
        f = F.silu(f * (1.0 + scale) + shift)
        return x + self.out_proj(f)


class DeGhostTemporalBridge(nn.Module):
    """Zero-initialized multi-dilation residual temporal de-ghosting block with optional V3 wide-field extension."""

    def __init__(self, channels=512, mid_ch=128, emb_dim=64, fp32_norm=False, wide_mode="none",
                 dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or nn
        self.fp32_norm = bool(fp32_norm)
        self.wide_mode = str(wide_mode)
        self.norm = ops.GroupNorm(32, channels, eps=1e-6, dtype=dtype, device=device)
        self.in_proj = ops.Conv3d(channels, mid_ch, 1, dtype=dtype, device=device)
        self.dw_d1 = ops.Conv3d(
            mid_ch, mid_ch, (5, 3, 3), padding=(2, 1, 1), dilation=(1, 1, 1), groups=mid_ch,
            dtype=dtype, device=device,
        )
        self.dw_d2 = ops.Conv3d(
            mid_ch, mid_ch, (5, 3, 3), padding=(4, 1, 1), dilation=(2, 1, 1), groups=mid_ch,
            dtype=dtype, device=device,
        )
        self.fuse = ops.Conv3d(mid_ch * 2, mid_ch, 1, dtype=dtype, device=device)
        self.emb_proj = ops.Linear(emb_dim, mid_ch * 2, dtype=dtype, device=device)
        self.out_proj = ops.Conv3d(mid_ch, channels, 1, dtype=dtype, device=device)
        if self.wide_mode == "win_attn":
            self.wide_ext = _Windowed3DAttentionExt(channels=channels, dim=192, heads=6, emb_dim=emb_dim,
                                                    dtype=dtype, device=device, operations=ops)
        elif self.wide_mode == "ms_pyramid":
            self.wide_ext = _MultiScalePyramidExt(channels=channels, mid_ch=128, emb_dim=emb_dim,
                                                  dtype=dtype, device=device, operations=ops)
        else:
            self.wide_ext = None

    def forward(self, x, out_emb):
        nx = _fp32_group_norm(x, self.norm) if self.fp32_norm else self.norm(x)
        h = self.in_proj(F.silu(nx))
        f = self.fuse(torch.cat((self.dw_d1(h), self.dw_d2(h)), dim=1))
        scale, shift = _film_mod(self.emb_proj, out_emb, f.dtype)
        f = F.silu(f * (1.0 + scale) + shift)
        x = x + self.out_proj(f)
        if self.wide_ext is not None:
            x = self.wide_ext(x, out_emb)
        return x


class C16MotionRefiner(nn.Module):
    """V3-A: slab-exact lightweight motion-gated ch16..23 side-head (512 -> 128 -> 8)."""

    def __init__(self, channels=512, mid_ch=128, emb_dim=64, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or nn
        self.in_proj = ops.Conv3d(channels, mid_ch, 1, dtype=dtype, device=device)
        self.mot_proj = ops.Conv3d(1, mid_ch, 1, dtype=dtype, device=device)
        self.emb_proj = ops.Linear(emb_dim, mid_ch * 2, dtype=dtype, device=device)
        self.dw = ops.Conv3d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch, dtype=dtype, device=device)
        self.pw = ops.Conv3d(mid_ch, mid_ch, 1, dtype=dtype, device=device)
        self.out_proj = ops.Conv3d(mid_ch, 8, 1, dtype=dtype, device=device)

    def forward(self, h, out_emb):
        if h.shape[2] > 1:
            td = h.float().diff(dim=2).abs().mean(dim=1, keepdim=True)
            mot = 0.5 * (
                torch.cat((td[:, :, :1], td), dim=2) + torch.cat((td, td[:, :, -1:]), dim=2)
            )
            mot = mot.clamp(0.0, 4.0).to(h.dtype)
        else:
            mot = h.new_zeros((h.shape[0], 1, h.shape[2], h.shape[3], h.shape[4]))
        f = self.in_proj(h) + self.mot_proj(mot)
        scale, shift = _film_mod(self.emb_proj, out_emb, f.dtype)
        f = F.silu(f * (1.0 + scale) + shift)
        f = F.silu(self.pw(self.dw(f)))
        return self.out_proj(f)


class _RFLoRAConv3d(nn.Module):
    """V3-B: lightweight low-rank Conv3d residual adapter used only during RF passes."""

    def __init__(self, channels=512, rank=32, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or nn
        self.down = ops.Conv3d(channels, rank, 3, padding=1, bias=False, dtype=dtype, device=device)
        self.up = ops.Conv3d(rank, channels, 1, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        return self.up(self.down(x))


class MiniMaxH3TemporalLatentUpscaler(MiniMaxH3LatentUpscaler):
    """Core MiniMaxH3LatentUpscaler extended with temporal/phase/deghost/V3-A/V3-B modules."""

    def __init__(self, in_channels=24, channels=512, in_blocks=12, out_blocks=12, temporal_kernel=5,
                 has_temporal=True, has_phase=False, has_deghost=False, deghost_fp32_norm=False,
                 deghost_wide_mode="none", has_motion_warp=False, has_c16_head=False,
                 has_rf_head=False, rf_lora_rank=32, rf_steps=2, rf_sigma_init=0.20,
                 native_4x=False, max_t_embed=2.0, dtype=None, device=None, operations=None):
        super().__init__(
            in_channels=in_channels, channels=channels, in_blocks=in_blocks, out_blocks=out_blocks,
            temporal_kernel=temporal_kernel, dtype=dtype, device=device, operations=operations,
        )
        self.has_temporal = has_temporal
        self.has_phase = has_phase
        self.has_deghost = bool(has_deghost)
        self.deghost_fp32_norm = bool(deghost_fp32_norm)
        self.deghost_wide_mode = str(deghost_wide_mode)
        self.has_motion_warp = bool(has_motion_warp)
        self.has_c16_head = bool(has_c16_head)
        self.has_rf_head = bool(has_rf_head)
        self.rf_steps = int(rf_steps)
        self.rf_sigma_init = float(rf_sigma_init)
        self.native_4x = bool(native_4x)
        self.max_t_embed = float(max_t_embed)
        if has_temporal:
            self.t_embed = nn.Sequential(
                operations.Linear(1, 64, dtype=dtype, device=device), nn.SiLU(),
                operations.Linear(64, 64, dtype=dtype, device=device),
            )
        else:
            self.t_embed = None
        if has_phase:
            self.in_phase_mlp = nn.Sequential(
                operations.Linear(8, 64, dtype=dtype, device=device), nn.SiLU(),
                operations.Linear(64, 64, dtype=dtype, device=device),
            )
            self.out_phase_mlp = nn.Sequential(
                operations.Linear(21, 128, dtype=dtype, device=device), nn.SiLU(),
                operations.Linear(128, 64, dtype=dtype, device=device),
            )
        else:
            self.in_phase_mlp = None
            self.out_phase_mlp = None
        if has_deghost:
            self.deghost_bridge = DeGhostTemporalBridge(
                channels=channels, mid_ch=128, emb_dim=64, fp32_norm=deghost_fp32_norm,
                wide_mode=deghost_wide_mode, dtype=dtype, device=device, operations=operations,
            )
        else:
            self.deghost_bridge = None
        if has_motion_warp:
            self.motion_warp = MotionWarpTemporalResampler(
                channels=channels, proj_ch=64, emb_dim=64, max_shift=8.0,
                dtype=dtype, device=device, operations=operations,
            )
        else:
            self.motion_warp = None
        if has_c16_head:
            self.c16_head = C16MotionRefiner(
                channels=channels, mid_ch=128, emb_dim=64, dtype=dtype, device=device, operations=operations,
            )
        else:
            self.c16_head = None
        if has_rf_head:
            self.rf_conv_in = operations.Conv3d(48, channels, 3, padding=1, dtype=dtype, device=device)
            self.rf_sigma_embed = nn.Sequential(
                operations.Linear(1, 64, dtype=dtype, device=device),
                nn.SiLU(),
                operations.Linear(64, 64, dtype=dtype, device=device),
            )
            self.rf_in_loras = nn.ModuleDict()
            for i, blk in enumerate(self.in_blocks):
                if isinstance(blk, ResBlockEmb3D):
                    self.rf_in_loras[f"b{i}_in"] = _RFLoRAConv3d(
                        channels, rf_lora_rank, dtype=dtype, device=device, operations=operations)
                    self.rf_in_loras[f"b{i}_out"] = _RFLoRAConv3d(
                        channels, rf_lora_rank, dtype=dtype, device=device, operations=operations)
            self.rf_out_loras = nn.ModuleDict()
            for i, blk in enumerate(self.out_blocks):
                if isinstance(blk, ResBlockEmb3D):
                    self.rf_out_loras[f"b{i}_in"] = _RFLoRAConv3d(
                        channels, rf_lora_rank, dtype=dtype, device=device, operations=operations)
                    self.rf_out_loras[f"b{i}_out"] = _RFLoRAConv3d(
                        channels, rf_lora_rank, dtype=dtype, device=device, operations=operations)
            self.rf_norm_out = operations.GroupNorm(32, channels, eps=1e-5, dtype=dtype, device=device)
            self.rf_conv_out = operations.Conv3d(channels, in_channels, 3, padding=1, dtype=dtype, device=device)
        else:
            self.rf_conv_in = None
            self.rf_sigma_embed = None
            self.rf_in_loras = None
            self.rf_out_loras = None
            self.rf_norm_out = None
            self.rf_conv_out = None

    @staticmethod
    def _run_rf_resblock(block, x, emb, lora_in, lora_out):
        scale, shift = block.emb_layers(emb)[0].chunk(2)
        h = torch.empty_like(x)
        stats = clip_stats(x, block.in_layers[0])
        for t0, t1, a, b in slabs(x.shape[2], 1):
            ns = norm_silu(x[:, :, a:b], block.in_layers[0], stats)
            h[:, :, t0:t1] = (conv3d_cl(block.in_layers[2], ns) + lora_in(ns))[:, :, t0 - a:t1 - a]
        stats = clip_stats(h, block.out_norm)
        for t0, t1, a, b in slabs(x.shape[2], 1):
            ns = norm_silu(h[:, :, a:b], block.out_norm, stats, scale, shift)
            x[:, :, t0:t1] += (conv3d_cl(block.out_layers[2], ns) + lora_out(ns))[:, :, t0 - a:t1 - a]
        return x

    def _run_rf_blocks(self, blocks, loras, x, emb):
        for i, block in enumerate(blocks):
            if isinstance(block, ResBlockEmb3D):
                x = self._run_rf_resblock(block, x, emb, loras[f"b{i}_in"], loras[f"b{i}_out"])
            else:
                x = block(x)
        return x

    def _predict_rf_x0(self, z_t, z_init, t_scalar, mean, std):
        z_t_n = (z_t - mean) / std
        z_i_n = (z_init - mean) / std
        zero = torch.zeros((1, 1), device=z_t.device, dtype=z_t.dtype)
        emb = self.embed(zero)
        if self.t_embed is not None:
            emb = emb + self.t_embed(zero)
        emb = emb + self.rf_sigma_embed(torch.full((1, 1), float(t_scalar), device=z_t.device, dtype=z_t.dtype))
        inp = torch.cat((z_t_n, z_i_n), dim=1)
        h = self.rf_conv_in(inp).contiguous(memory_format=torch.channels_last_3d)
        h = self._run_rf_blocks(self.in_blocks, self.rf_in_loras, h, emb)
        h = self._run_rf_blocks(self.out_blocks, self.rf_out_loras, h, emb)
        delta = torch.empty((h.shape[0], self.rf_conv_out.out_channels) + tuple(h.shape[2:]), device=h.device, dtype=h.dtype)
        stats = clip_stats(h, self.rf_norm_out)
        for t0, t1, a, b in slabs(h.shape[2], 1):
            delta[:, :, t0:t1] = conv3d_cl(
                self.rf_conv_out, norm_silu(h[:, :, a:b], self.rf_norm_out, stats)
            )[:, :, t0 - a:t1 - a]
        del h
        return z_init + delta * std

    def _sample_rf(self, z_init, mean, std, steps=None, sigma_init=None, seed=42):
        n_steps = self.rf_steps if steps is None else int(steps)
        if n_steps <= 0 or not self.has_rf_head:
            return z_init
        sig0 = self.rf_sigma_init if sigma_init is None else float(sigma_init)
        gen = torch.Generator(device=z_init.device)
        gen.manual_seed(int(seed))
        eps = torch.randn(z_init.shape, generator=gen, device=z_init.device, dtype=torch.float32)
        z = (z_init.float() + sig0 * std.float() * eps).to(z_init.dtype)
        ts = torch.linspace(1.0, 0.0, n_steps + 1).tolist()
        for i in range(n_steps):
            t_cur, t_next = ts[i], ts[i + 1]
            x0_hat = self._predict_rf_x0(z, z_init, t_cur, mean, std)
            if t_next <= 0.0:
                z = x0_hat
            else:
                ratio = t_next / t_cur
                z = (ratio * z.float() + (1.0 - ratio) * x0_hat.float()).to(z_init.dtype)
        return z

    @staticmethod
    def _run_resblock_per_token(block, x, emb):
        emb_out = block.emb_layers(emb)
        scale, shift = emb_out.transpose(0, 1).contiguous().view(1, -1, emb_out.shape[0], 1, 1).chunk(2, dim=1)
        h = torch.empty_like(x)
        stats = clip_stats(x, block.in_layers[0])
        for t0, t1, a, b in slabs(x.shape[2], 1):
            h[:, :, t0:t1] = conv3d_cl(block.in_layers[2], norm_silu(x[:, :, a:b], block.in_layers[0], stats))[:, :, t0 - a:t1 - a]
        norm = block.out_norm
        g = norm.num_groups
        n, c, t, hh, ww = h.shape
        out_stats = clip_stats(h, norm)
        mean = out_stats[:, :, 0].float().view(n, g, 1, 1, 1, 1)
        rstd = out_stats[:, :, 1].float().view(n, g, 1, 1, 1, 1)
        weight, bias, offload_stream = comfy.ops.cast_bias_weight(norm, h, offloadable=True)
        try:
            w_v = weight.float().view(1, c, 1, 1, 1)
            b_v = bias.float().view(1, c, 1, 1, 1)
            for t0, t1, a, b in slabs(t, 1):
                slab = h[:, :, a:b].float().view(n, g, c // g, b - a, hh, ww)
                normed = ((slab - mean) * rstd).view(n, c, b - a, hh, ww) * w_v + b_v
                mod = F.silu(normed * (1.0 + scale[:, :, a:b].float()) + shift[:, :, a:b].float()).to(h.dtype)
                mod = mod.contiguous(memory_format=torch.channels_last_3d)
                x[:, :, t0:t1] += conv3d_cl(block.out_layers[2], mod)[:, :, t0 - a:t1 - a]
        finally:
            comfy.ops.uncast_bias_weight(norm, weight, bias, offload_stream)
        return x

    def _run_blocks_with_emb(self, blocks, x, emb):
        if emb.shape[0] == 1:
            return self.run_blocks(blocks, x, emb)
        for block in blocks:
            x = self._run_resblock_per_token(block, x, emb) if isinstance(block, ResBlockEmb3D) else block(x)
        return x

    def memory_required(self, shape, size):
        n, _, t_in, h_in, w_in = shape
        t_out, h_out, w_out = size
        t_max = max(t_in, t_out)
        hw_max = max(h_in * w_in, h_out * w_out)
        return n * self.conv_in.out_channels * (2 * t_max + 96) * hw_max * self.dtype.itemsize

    def forward_temporal(self, x, ratio=1.0, needs_temporal=False, source_times=None,
                         target_times=None, t_embed_max=None, rf_steps=None, rf_seed=42):
        mean = torch.tensor(LATENTS_MEAN, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
        x = (x - mean) / std
        spatial = self.embed(torch.full((1, 1), 0.0, device=x.device, dtype=x.dtype))
        if self.t_embed is not None:
            cap = self.max_t_embed if t_embed_max is None else float(t_embed_max)
            embed_value = min(float(ratio) - 1.0, cap)
            temporal = self.t_embed(torch.full((1, 1), embed_value, device=x.device, dtype=x.dtype))
            emb = spatial + temporal
        else:
            emb = spatial
        if self.in_phase_mlp is not None and needs_temporal and source_times is not None and target_times is not None:
            in_emb = emb + self.in_phase_mlp(_compute_in_phase_features(x.shape[2], x.device, x.dtype))
            out_emb = emb + self.out_phase_mlp(_compute_out_phase_features(source_times, target_times, x.device, x.dtype))
        else:
            in_emb = emb
            out_emb = emb
        x = self.conv_in(x).contiguous(memory_format=torch.channels_last_3d)
        x = self._run_blocks_with_emb(self.in_blocks, x, in_emb)
        if needs_temporal:
            if self.motion_warp is not None:
                x = self.motion_warp(x, source_times, target_times, out_emb).contiguous(
                    memory_format=torch.channels_last_3d)
            else:
                x = _resample_temporal(x, source_times, target_times)
            if self.deghost_bridge is not None:
                x = self.deghost_bridge(x, out_emb).contiguous(memory_format=torch.channels_last_3d)
        x = self._run_blocks_with_emb(self.out_blocks, x, out_emb)
        out = torch.empty((x.shape[0], self.conv_out.out_channels) + tuple(x.shape[2:]),
                          device=x.device, dtype=x.dtype)
        stats = clip_stats(x, self.norm_out)
        for t0, t1, a, b in slabs(x.shape[2], 1):
            h_slab = norm_silu(x[:, :, a:b], self.norm_out, stats)
            out_slab = conv3d_cl(self.conv_out, h_slab)
            if needs_temporal and self.c16_head is not None:
                emb_slab = out_emb[a:b] if out_emb.shape[0] > 1 else out_emb
                out_slab[:, 16:] = out_slab[:, 16:] + self.c16_head(h_slab, emb_slab)
            out[:, :, t0:t1] = out_slab[:, :, t0 - a:t1 - a]
        del x
        z_out = torch.addcmul(mean, out, std)
        if needs_temporal and self.has_rf_head:
            z_out = self._sample_rf(z_out, mean, std, steps=rf_steps, seed=rf_seed)
        return z_out


def load_resizer(checkpoint_path, device=None):
    path_str = str(Path(checkpoint_path).resolve())
    mtime = os.path.getmtime(path_str)
    cache_key = (path_str, mtime)
    cached = _RESIZER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    sd = _strip_prefix(comfy.utils.load_torch_file(path_str, safe_load=True))
    fast_disk = comfy.storage.state_dict_fast_disk(sd) if hasattr(comfy.storage, "state_dict_fast_disk") else False
    dtype = sd["conv_in.weight"].dtype
    has_temporal = "t_embed.0.weight" in sd
    has_phase = "in_phase_mlp.0.weight" in sd and "out_phase_mlp.0.weight" in sd
    has_deghost = "deghost_bridge.out_proj.weight" in sd
    # Architecture flags for drop-in checkpoint versions (V1/V2/V3-A/V3-B and
    # anything else following the same upstream metadata conventions).
    has_motion_warp = "motion_warp.flow_head.weight" in sd
    has_c16_head = "c16_head.out_proj.weight" in sd
    has_rf_head = "rf_conv_in.weight" in sd and "rf_conv_out.weight" in sd
    meta = {}
    if path_str.lower().endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path_str, framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
    native_4x = str(meta.get("native_4x", "")).strip().lower() in ("1", "true", "yes")
    max_t_embed = float(meta.get("max_t_embed", "3.0" if native_4x else "2.0"))
    deghost_fp32_norm = str(meta.get("deghost_fp32_norm", "0")).strip().lower() in ("1", "true", "yes")
    if "deghost_bridge.wide_ext.qkv.weight" in sd:
        deghost_wide_mode = "win_attn"
    elif "deghost_bridge.wide_ext.dw_s4.weight" in sd:
        deghost_wide_mode = "ms_pyramid"
    else:
        deghost_wide_mode = str(meta.get("deghost_wide_mode", "none"))
    rf_lora_rank = int(sd["rf_in_loras.b0_in.down.weight"].shape[0]) if "rf_in_loras.b0_in.down.weight" in sd else int(meta.get("rf_lora_rank", "32"))
    rf_steps = int(meta.get("rf_steps", "2"))
    rf_sigma_init = float(meta.get("rf_sigma_init", "0.20"))
    model = MiniMaxH3TemporalLatentUpscaler(
        in_channels=sd["conv_in.weight"].shape[1],
        channels=sd["conv_in.weight"].shape[0],
        in_blocks=len({k.split(".")[1] for k in sd if k.startswith("in_blocks.") and ".in_layers." in k}),
        out_blocks=len({k.split(".")[1] for k in sd if k.startswith("out_blocks.") and ".in_layers." in k}),
        temporal_kernel=sd["in_blocks.1.dwconv.weight"].shape[2],
        has_temporal=has_temporal, has_phase=has_phase, has_deghost=has_deghost,
        deghost_fp32_norm=deghost_fp32_norm, deghost_wide_mode=deghost_wide_mode,
        has_motion_warp=has_motion_warp, has_c16_head=has_c16_head,
        has_rf_head=has_rf_head, rf_lora_rank=rf_lora_rank,
        rf_steps=rf_steps, rf_sigma_init=rf_sigma_init,
        native_4x=native_4x, max_t_embed=max_t_embed,
        dtype=dtype, operations=comfy.ops.disable_weight_init,
    )
    model.requires_grad_(False).eval()
    if hasattr(comfy.model_management, "archive_model_dtypes"):
        comfy.model_management.archive_model_dtypes(model)
    load_device = device if device is not None else comfy.model_management.get_torch_device()
    patcher = comfy.model_patcher.CoreModelPatcher(
        model, load_device=load_device,
        offload_device=comfy.model_management.unet_offload_device(),
        fast_disk=fast_disk,
    )
    model.load_state_dict(sd, assign=patcher.is_dynamic(), strict=True)
    del sd
    result = (patcher, None, dtype)
    _RESIZER_CACHE[cache_key] = result
    while len(_RESIZER_CACHE) > _MAX_CACHED_RESIZERS:
        _RESIZER_CACHE.pop(next(iter(_RESIZER_CACHE)))
    return result


@torch.no_grad()
def expand_video(video, target_tokens, ratio, checkpoint_path, device, motion=None,
                 target_source_times=None, uniform_first=False, loaded=None, t_embed_max=None):
    if motion is None:
        motion = _timeline
    if loaded is None:
        patcher, _, dtype = load_resizer(checkpoint_path, device)
    else:
        patcher, _, dtype = loaded
    source_times = motion._token_centers(video.shape[2])
    needs_temporal = (
        uniform_first or target_source_times is not None
        or float(ratio) != 1.0 or video.shape[2] != target_tokens
    )
    target_times = [center / ratio for center in motion._token_centers(target_tokens)]
    out_t = len(target_times) if needs_temporal else video.shape[2]
    h_out, w_out = video.shape[3], video.shape[4]
    load_dev = patcher.load_device
    full_mem_req = patcher.model.memory_required(video.shape, (out_t, h_out, w_out))
    model_bytes = getattr(patcher, "size", 0) or (256 * 1024 * 1024)
    would_evict_unet = (
        load_dev.type == "cuda" and out_t > 20
        and comfy.model_management.get_free_memory(load_dev) < (int(full_mem_req) + int(model_bytes) + 256 * 1024 * 1024)
    )
    if (out_t > 40 and out_t * h_out * w_out > 110_000) or would_evict_unet:
        eff_targets = list(target_times) if needs_temporal else list(source_times)
        t_in = int(video.shape[2])
        chunk_core = 15 if would_evict_unet and out_t * h_out * w_out <= 110_000 else 30
        halo = 5
        out_buf = torch.empty((video.shape[0], video.shape[1], out_t, h_out, w_out),
                              dtype=video.dtype, device=video.device)
        for c0 in range(0, out_t, chunk_core):
            c1 = min(out_t, c0 + chunk_core)
            w0 = max(0, c0 - halo)
            w1 = min(out_t, c1 + halo)
            sub_targets = eff_targets[w0:w1]
            if needs_temporal:
                t_lo = float(sub_targets[0]) - 6.0
                t_hi = float(sub_targets[-1]) + 6.0
                s0 = 0
                while s0 + 5 < t_in and source_times[s0 + 5] <= t_lo:
                    s0 += 5
                s1 = t_in
                while s1 - 1 > s0 + 2 and source_times[s1 - 2] >= t_hi:
                    s1 -= 1
                if s1 - s0 < 2:
                    s0 = max(0, (s0 // 5) * 5)
                    s1 = min(t_in, max(s0 + 2, s1))
            else:
                s0, s1 = w0, w1
            sub_src = source_times[s0:s1]
            sub_vid = video[:, :, s0:s1]
            sub_out = _expand_video_single(
                sub_vid, patcher=patcher, dtype=dtype, ratio=ratio,
                needs_temporal=needs_temporal, source_times=sub_src,
                target_times=sub_targets, t_embed_max=t_embed_max,
            )
            if int(sub_out.shape[2]) != (w1 - w0):
                raise RuntimeError(
                    f"Chunked expand_video produced {sub_out.shape[2]} tokens for window [{w0}:{w1}]."
                )
            keep_start = c0 - w0
            keep_end = keep_start + (c1 - c0)
            out_buf[:, :, c0:c1] = sub_out[:, :, keep_start:keep_end]
            del sub_out
        return out_buf
    return _expand_video_single(
        video, patcher=patcher, dtype=dtype, ratio=ratio,
        needs_temporal=needs_temporal, source_times=source_times,
        target_times=target_times, t_embed_max=t_embed_max,
    )


@torch.no_grad()
def _expand_video_single(video, *, patcher, dtype, ratio, needs_temporal,
                         source_times, target_times, t_embed_max):
    out_t = len(target_times) if needs_temporal else video.shape[2]
    out_hw = (video.shape[3], video.shape[4])
    mem_req = patcher.model.memory_required(video.shape, (out_t, out_hw[0], out_hw[1]))
    load_dev = patcher.load_device
    model_bytes = getattr(patcher, "size", 0) or (256 * 1024 * 1024)
    needed_bytes = int(mem_req) + int(model_bytes) + 256 * 1024 * 1024
    if load_dev.type == "cuda" and comfy.model_management.get_free_memory(load_dev) >= needed_bytes:
        try:
            patcher.model.to(load_dev)
            x = video.to(device=load_dev, dtype=dtype)
            out = patcher.model.forward_temporal(
                x, ratio=ratio, needs_temporal=needs_temporal,
                source_times=source_times, target_times=target_times,
                t_embed_max=t_embed_max,
            )
            result = out.to(video)
            del x, out
            patcher.model.to(patcher.offload_device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return result
        except torch.OutOfMemoryError:
            patcher.model.to(patcher.offload_device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    comfy.model_management.load_models_gpu([patcher], memory_required=mem_req)
    x = video.to(device=patcher.load_device, dtype=dtype)
    out = patcher.model.forward_temporal(
        x, ratio=ratio, needs_temporal=needs_temporal,
        source_times=source_times, target_times=target_times,
        t_embed_max=t_embed_max,
    )
    result = out.to(video)
    del x, out
    comfy.model_management.unload_model_and_clones(patcher)
    comfy.model_management.soft_empty_cache()
    return result


# ---------------------------------------------------------------------------
# Latent motion detection + helpers (from the companion pack's node module)
# ---------------------------------------------------------------------------
def _video(samples):
    video = samples["samples"]
    if getattr(video, "is_nested", False) and hasattr(video, "unbind"):
        video = video.unbind()[0]
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError("Expected an H3 video latent shaped [batch, 24, time, height, width].")
    if video.shape[2] < 2 or (video.shape[2] - 2) % 5:
        raise ValueError("The H3 source latent must have 5k+2 time tokens (17k+5 pixel frames).")
    return video


def _audio(samples):
    raw = samples["samples"]
    if getattr(raw, "is_nested", False) and hasattr(raw, "unbind"):
        parts = raw.unbind()
        if len(parts) > 1:
            return parts[1]
    return None


def _latent_norm_preserving_unsharp(video, strength=0.0):
    amount = float(strength or 0.0)
    if amount <= 1e-6 or video.ndim != 5 or video.shape[3] < 3 or video.shape[4] < 3:
        return video
    b, c, t, h, w = video.shape
    v = video.float().permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    orig_norm = v.norm(dim=1, keepdim=True).clamp_min(1e-6)
    kernel = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32, device=v.device,
    ) / 16.0
    kernel = kernel.view(1, 1, 3, 3).expand(c, 1, 3, 3)
    blur = F.conv2d(F.pad(v, (1, 1, 1, 1), mode="reflect"), kernel, groups=c)
    sharp = v + amount * (v - blur)
    sharp = sharp * (orig_norm / sharp.norm(dim=1, keepdim=True).clamp_min(1e-6))
    return sharp.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).to(dtype=video.dtype)


def _stretch_audio_latent(src_audio, holds, target_len):
    world_len = len(holds)
    dilated_len = sum(holds)
    src_len = src_audio.shape[-1]
    if src_len == target_len and all(int(hold) == 1 for hold in holds):
        return src_audio.clone()
    holds_t = torch.tensor(holds, dtype=torch.float64)
    cum = torch.zeros(world_len + 1, dtype=torch.float64)
    cum[1:] = torch.cumsum(holds_t, dim=0)
    dil_frames = (torch.arange(target_len, dtype=torch.float64) + 0.5) * (dilated_len / float(target_len))
    idx = torch.searchsorted(cum[1:].contiguous(), dil_frames, right=True).clamp(0, world_len - 1)
    frac = (dil_frames - cum[idx]) / holds_t[idx].clamp_min(1.0)
    src_frames = idx.to(torch.float64) + frac
    src_pos = (src_frames * (src_len / float(world_len)) - 0.5).clamp(0.0, float(src_len - 1))
    lo = torch.floor(src_pos).to(torch.long)
    hi = (lo + 1).clamp(max=src_len - 1)
    weight = (src_pos - lo.to(torch.float64)).to(device=src_audio.device, dtype=src_audio.dtype)
    return src_audio.index_select(-1, lo.to(src_audio.device)).lerp(
        src_audio.index_select(-1, hi.to(src_audio.device)), weight
    )


def _auto_block_metrics(video):
    vid = video.detach().float()
    token_count = vid.shape[2]
    world_len = (token_count - 2) // 5 * 17 + 5
    block_count = (token_count - 2) // 5 + 1
    scores, peak_steps, global_means = [], [], []
    for block_idx in range(block_count):
        base = 5 * block_idx
        if block_idx < block_count - 1:
            diff_4f = (vid[:, :, base + 2:base + 5] - vid[:, :, base + 1:base + 4]).pow(2).mean(dim=1).sqrt()
            step_scores = [
                float(torch.quantile(diff_4f[:, step].flatten(), 0.98) - torch.quantile(diff_4f[:, step].flatten(), 0.50))
                for step in range(3)
            ]
            if block_idx > 0:
                diff_seam = (vid[:, :, base + 1:base + 2] - vid[:, :, base - 1:base]).pow(2).mean(dim=1).sqrt() * (4.0 / 5.0)
                seam_flat = diff_seam.flatten()
                step_scores.append(float(torch.quantile(seam_flat, 0.98) - torch.quantile(seam_flat, 0.50)))
                gmean = float(0.75 * diff_4f.mean() + 0.25 * diff_seam.mean())
            else:
                gmean = float(diff_4f.mean())
            excess = sorted(step_scores, reverse=True)
            peak_steps.append(excess[0])
            scores.append(0.60 * excess[0] + 0.40 * excess[1])
            global_means.append(gmean)
        else:
            if base == 0:
                if token_count >= 2:
                    diff_tail = (vid[:, :, 1:2] - vid[:, :, 0:1]).pow(2).mean(dim=1).sqrt() * (4.0 / 2.5)
                else:
                    scores.append(0.0)
                    peak_steps.append(0.0)
                    global_means.append(0.0)
                    continue
            else:
                diff_tail = (vid[:, :, base + 1:base + 2] - vid[:, :, base - 1:base]).pow(2).mean(dim=1).sqrt() * (4.0 / 5.0)
            flat = diff_tail.flatten()
            tail_score = float(torch.quantile(flat, 0.98) - torch.quantile(flat, 0.50))
            peak_steps.append(tail_score)
            scores.append(tail_score)
            global_means.append(float(diff_tail.mean()))
    return world_len, scores, peak_steps, global_means


def _auto_motion_windows(video, abs_thresh=0.45, rel_ratio=0.55):
    world_len, scores, peak_steps, global_means = _auto_block_metrics(video)
    clip_peak = max(peak_steps) if peak_steps else 0.0
    gate = max(abs_thresh, clip_peak * rel_ratio)
    burst_gate = max(0.75, gate + 0.10)
    windows = []
    last_block = len(scores) - 1
    for block_idx, (score, peak_step, gmean) in enumerate(zip(scores, peak_steps, global_means)):
        is_short_tail = block_idx == last_block and (world_len - block_idx * 17) <= 5
        score_gate = max(gate, 0.55) if is_short_tail else gate
        peak_gate = max(burst_gate, 0.85) if is_short_tail else burst_gate
        gmean_hit = gmean >= (1.05 if is_short_tail else 0.90)
        if score >= score_gate or peak_step >= peak_gate or gmean_hit:
            start = block_idx * 17
            end = min(world_len, (block_idx + 1) * 17)
            if windows and windows[-1][1] == start:
                windows[-1] = (windows[-1][0], end)
            else:
                windows.append((start, end))
    return windows, [round(s, 3) for s in scores], round(gate, 3)


def _auto_adaptive_block_dilations(video, low_thresh=0.45, high_thresh=0.82,
                                   rel_ratio=0.55, max_dilation=4, mid_thresh=0.65):
    world_len, scores, peak_steps, global_means = _auto_block_metrics(video)
    clip_peak = max(peak_steps) if peak_steps else 0.0
    low_gate = max(low_thresh, clip_peak * rel_ratio)
    if max_dilation >= 4:
        mid_base = 0.65 if mid_thresh is None else mid_thresh
        mid_gate = max(mid_base, low_gate + 0.08)
        high_gate = max(high_thresh, mid_gate + 0.12)
    else:
        mid_gate = None
        high_gate = max(high_thresh, low_gate + 0.10)
    block_dilations, windows = [], []
    last_block = len(scores) - 1
    for block_idx, (score, peak_step, gmean) in enumerate(zip(scores, peak_steps, global_means)):
        is_short_tail = block_idx == last_block and (world_len - block_idx * 17) <= 5
        score_low = max(low_gate, 0.55) if is_short_tail else low_gate
        gmean_low = 1.05 if is_short_tail else 0.90
        if max_dilation >= 4:
            peak_mid = max(mid_gate, 0.75) if is_short_tail else mid_gate
            peak_high = max(high_gate, 0.92) if is_short_tail else high_gate
            gmean_mid = 1.18 if is_short_tail else 1.05
            gmean_high = 1.32 if is_short_tail else 1.20
            if peak_step >= peak_high or gmean >= gmean_high:
                dil = 4
            elif peak_step >= peak_mid or gmean >= gmean_mid:
                dil = 3
            elif score >= score_low or gmean >= gmean_low:
                dil = 2
            else:
                dil = 1
        else:
            peak_high = max(high_gate, 0.85) if is_short_tail else high_gate
            gmean_high = 1.25 if is_short_tail else 1.10
            if peak_step >= peak_high or gmean >= gmean_high:
                dil = 3
            elif score >= score_low or gmean >= gmean_low:
                dil = 2
            else:
                dil = 1
        block_dilations.append(dil)
        if dil > 1:
            start = block_idx * 17
            end = min(world_len, (block_idx + 1) * 17)
            if windows and windows[-1][1] == start:
                windows[-1] = (windows[-1][0], end)
            else:
                windows.append((start, end))
    gates = ((round(low_gate, 3), round(mid_gate, 3), round(high_gate, 3))
             if mid_gate is not None else (round(low_gate, 3), round(high_gate, 3)))
    return block_dilations, windows, [round(s, 3) for s in scores], gates


def _block_holds(length, windows, dilation):
    holds = [1] * length
    for start, end in windows:
        first_block = start // 17 * 17
        last_block = min(length, ((end - 1) // 17 + 1) * 17)
        for frame in range(first_block, last_block):
            holds[frame] = dilation
    return holds


def _resolve_four_x_method(four_x_method, loaded_resizer=None, checkpoint_path=None):
    method = (four_x_method or "auto").strip().lower()
    if method in ("native_4x", "cascaded_2x2"):
        return method
    if loaded_resizer is not None and bool(getattr(loaded_resizer[0].model, "native_4x", False)):
        return "native_4x"
    if checkpoint_path and str(checkpoint_path).lower().endswith(".safetensors"):
        try:
            from safetensors import safe_open
            with safe_open(str(checkpoint_path), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
            if str(meta.get("native_4x", "")).strip().lower() in ("1", "true", "yes"):
                return "native_4x"
        except Exception:
            pass
    return "cascaded_2x2"


def _block_initialize(source, latent, checkpoint_path, block_dilations, world_len,
                      loaded_resizer=None, four_x_method="auto"):
    count = source.shape[2]
    device = model_management.get_torch_device()
    needed_dilations = sorted({dil for dil in block_dilations if dil > 1})
    owns_resizer = loaded_resizer is None and bool(needed_dilations)
    if owns_resizer:
        loaded_resizer = load_resizer(checkpoint_path, device)
    eff_four_x = _resolve_four_x_method(four_x_method, loaded_resizer=loaded_resizer,
                                        checkpoint_path=checkpoint_path)
    uniform_by_dil = {}
    slice_offset_by_dil = {}
    block_count = len(block_dilations)
    for dil in needed_dilations:
        matching = [idx for idx, d in enumerate(block_dilations) if d == dil]
        s_blk = max(0, matching[0] - 1)
        e_blk = min(block_count - 1, matching[-1] + 1)
        if s_blk == 0 and e_blk == block_count - 1:
            sub_src = source
            sub_world_len = world_len
            tok_offset = 0
        else:
            t0 = 5 * s_blk
            t1 = count if e_blk == block_count - 1 else 5 * (e_blk + 1) + 2
            sub_src = source[:, :, t0:t1]
            sub_world_len = (sub_src.shape[2] - 2) // 5 * 17 + 5
            tok_offset = t0
        _, _, _, uniform_count, _ = _timeline.temporal_insert_map([dil] * sub_world_len)
        if dil == 4 and eff_four_x == "cascaded_2x2":
            _, _, _, half_count, _ = _timeline.temporal_insert_map([2] * sub_world_len)
            half = expand_video(sub_src, half_count, 2, checkpoint_path, device, _timeline,
                                loaded=loaded_resizer)
            uniform_by_dil[dil] = expand_video(
                half, uniform_count, 2, checkpoint_path, device, _timeline, loaded=loaded_resizer,
            )
        elif dil == 4 and eff_four_x == "native_4x":
            uniform_by_dil[dil] = expand_video(
                sub_src, uniform_count, 4, checkpoint_path, device, _timeline,
                loaded=loaded_resizer, t_embed_max=3.0,
            )
        else:
            uniform_by_dil[dil] = expand_video(
                sub_src, uniform_count, dil, checkpoint_path, device, _timeline,
                loaded=loaded_resizer,
            )
        slice_offset_by_dil[dil] = tok_offset
    pieces = []
    for block_idx, token in enumerate(range(0, count, 5)):
        dil = block_dilations[block_idx]
        if dil > 1:
            uniform_vid = uniform_by_dil[dil]
            local_tok = token - slice_offset_by_dil[dil]
            first = local_tok * dil
            end = first + 5 * dil if token + 5 < count else uniform_vid.shape[2]
            pieces.append(uniform_vid[:, :, first:end])
        else:
            pieces.append(source[:, :, token:token + 5])
    expanded, audio = latent["samples"].unbind()
    video = torch.cat(pieces, dim=2)
    if video.shape[2] != expanded.shape[2]:
        raise RuntimeError("The block timeline and checkpoint token count differ.")
    return NestedTensor((video, audio)), source, eff_four_x


def _apply_block_mask(base_video, latent, holds):
    _, audio_mask = latent["noise_mask"].unbind()
    video, audio = latent["samples"].unbind()
    video_mask = torch.zeros_like(video[:, :1])
    frame_map = [frame for frame, hold in enumerate(holds) for _ in range(hold)]
    for token, (first, last) in enumerate(_timeline._token_frame_spans(video.shape[2])):
        support = frame_map[first:last + 1]
        if any(holds[frame] > 1 for frame in support):
            video_mask[:, :, token] = 1.0
        if first == last and support[0] % 17 == 0:
            native = support[0] // 17 * 5
            video[:, :, token] = base_video[:, :, native]
            if (support[0] == 0 or (support[0] > 0 and holds[support[0] - 1] == 1)
                    or holds[support[0]] == 1):
                video_mask[:, :, token] = 0.0
    latent["samples"] = NestedTensor((video, audio))
    latent["noise_mask"] = NestedTensor((video_mask, audio_mask))


def _dilate_video_tensor(vid, sub_holds, checkpoint_path, device, loaded_resizer, four_x_method="auto"):
    t_g = int(vid.shape[2])
    g_needs_temporal = any(int(h) > 1 for h in sub_holds) if sub_holds else False
    if not g_needs_temporal or t_g <= 1:
        return vid, loaded_resizer
    if (t_g - 2) % 5 == 0 and sub_holds:
        g_world_len = (t_g - 2) // 5 * 17 + 5
        if len(sub_holds) >= g_world_len:
            g_holds = [int(h) for h in sub_holds[:g_world_len]]
        else:
            g_holds = [int(h) for h in sub_holds] + [int(sub_holds[-1])] * (g_world_len - len(sub_holds))
        g_blocks = (t_g - 2) // 5 + 1
        g_block_dils = [g_holds[min(b * 17, g_world_len - 1)] for b in range(g_blocks)]
        g_out, _, _, _ = _timeline.insert_temporal_latent(
            {"samples": vid}, json.dumps({"world_len": g_world_len, "holds": g_holds})
        )
        if loaded_resizer is None:
            loaded_resizer = load_resizer(checkpoint_path, device)
        g_res, _, _ = _block_initialize(
            vid, g_out, checkpoint_path, g_block_dils, g_world_len,
            loaded_resizer=loaded_resizer, four_x_method=four_x_method,
        )
        cur_vid = g_res.unbind()[0] if isinstance(g_res, NestedTensor) else g_res
        return cur_vid, loaded_resizer
    scale_t = float(sum(sub_holds)) / float(max(1, len(sub_holds)))
    tgt_t = max(2, int(round(t_g * scale_t)))
    aligned = F.interpolate(vid.float(), size=(tgt_t, int(vid.shape[3]), int(vid.shape[4])),
                            mode="trilinear", align_corners=False).to(vid.dtype)
    return aligned, loaded_resizer


def _slice_h3_conditioning_for_crop(conditioning, f0, f1, a0, a1):
    out_cond = []
    for tensor, meta in conditioning:
        new_meta = dict(meta)
        kfs = meta.get("minimax_keyframes")
        if kfs:
            new_kfs = []
            for kf in kfs:
                if "resolved_frame_index" not in kf and "frame_index" not in kf:
                    new_kfs.append(dict(kf))
                    continue
                f_idx = float(kf.get("resolved_frame_index", kf.get("frame_index", 0)))
                vid_lat = kf.get("latent")
                aud_lat = kf.get("audio_latent")
                if vid_lat is not None:
                    t_guide = int(vid_lat.shape[2])
                    kept_chunks = []
                    for g in range(0, t_guide, 5):
                        c_start = f_idx + _timeline._tok_start_frame(g)
                        c_end = f_idx + _timeline._tok_start_frame(min(g + 5, t_guide))
                        if c_start < f1 and c_end > f0:
                            kept_chunks.append(g)
                    if kept_chunks:
                        g_first = kept_chunks[0]
                        g_last = min(t_guide, kept_chunks[-1] + 5)
                        v_entry = {k: v for k, v in kf.items() if k != "audio_latent"}
                        v_entry["latent"] = vid_lat[:, :, g_first:g_last].clone()
                        v_entry["resolved_frame_index"] = int(round(f_idx + _timeline._tok_start_frame(g_first) - f0))
                        new_kfs.append(v_entry)
                if aud_lat is not None:
                    a_guide = int(aud_lat.shape[-1])
                    s = 5.0 / 3.0
                    q = s * f_idx
                    j0 = max(0, int(math.ceil(a0 - q)))
                    j1 = min(a_guide, int(math.ceil(a1 - q)))
                    if j1 > j0:
                        a_entry = {k: v for k, v in kf.items() if k != "latent"}
                        a_entry["audio_latent"] = aud_lat[..., j0:j1].clone()
                        a_entry["resolved_frame_index"] = (q + j0 - a0) / s
                        new_kfs.append(a_entry)
            if new_kfs:
                new_meta["minimax_keyframes"] = new_kfs
            else:
                new_meta.pop("minimax_keyframes", None)
        out_cond.append([tensor, new_meta])
    return out_cond


def _remap_conditioning(positive, video, holds, world_len, expanded, checkpoint_path,
                        device, loaded_resizer, four_x_method="auto"):
    starts = list(accumulate([0, *holds]))
    adjusted = []
    for embedding, metadata in positive:
        options = dict(metadata) if isinstance(metadata, dict) else metadata
        if isinstance(options, dict):
            kfs = metadata.get("minimax_keyframes")
            if kfs:
                remapped = []
                for keyframe in kfs:
                    if "resolved_frame_index" not in keyframe:
                        remapped.append(dict(keyframe))
                        continue
                    frame = keyframe["resolved_frame_index"]
                    first = math.floor(frame)
                    if not 0 <= first < world_len:
                        raise ValueError(
                            f"H3 guide frame {frame} is outside the {world_len}-frame source clip."
                        )
                    pos = starts[first] + (frame - first) * holds[first]
                    if isinstance(frame, int):
                        pos = int(pos)
                    updated = {**keyframe, "resolved_frame_index": pos}
                    kf_latent = keyframe.get("latent")
                    if kf_latent is not None and kf_latent.shape[2] > 1:
                        kf_wlen = ((int(kf_latent.shape[2]) - 2) // 5 * 17 + 5
                                   if (int(kf_latent.shape[2]) - 2) % 5 == 0 else world_len - first)
                        sub_h = holds[first:min(world_len, first + max(1, kf_wlen))]
                        dil_kf, loaded_resizer = _dilate_video_tensor(
                            kf_latent, sub_h, checkpoint_path, device, loaded_resizer, four_x_method
                        )
                        updated["latent"] = dil_kf
                        if keyframe.get("audio_latent") is not None:
                            kf_aud = keyframe["audio_latent"]
                            tgt_a = _timeline._audio_latent_t(sum(sub_h))
                            updated["audio_latent"] = _stretch_audio_latent(kf_aud, sub_h, tgt_a).to(kf_aud)
                    remapped.append(updated)
                options["minimax_keyframes"] = sorted(
                    remapped, key=lambda item: item.get("resolved_frame_index", 0)
                )
            refs = metadata.get("minimax_refs")
            if refs:
                new_refs = []
                for blk in refs:
                    if (isinstance(blk, dict) and blk.get("kind") in ("video", "video_audio")
                            and blk.get("latent") is not None
                            and int(blk["latent"].shape[2]) == int(video.shape[2])):
                        rlat = blk["latent"]
                        dil_r, loaded_resizer = _dilate_video_tensor(
                            rlat, holds, checkpoint_path, device, loaded_resizer, four_x_method
                        )
                        nb = {
                            **blk, "latent": dil_r,
                            "latent_t": int(dil_r.shape[2]),
                            "latent_h": int(dil_r.shape[3]),
                            "latent_w": int(dil_r.shape[4]),
                        }
                        if nb.get("audio_latent") is not None:
                            tgt_ra = _timeline._audio_latent_t(expanded)
                            nb["audio_latent"] = _stretch_audio_latent(
                                nb["audio_latent"], holds, tgt_ra
                            ).to(nb["audio_latent"])
                            nb["ref_audio_t"] = int(nb["audio_latent"].shape[-1])
                        new_refs.append(nb)
                        continue
                    new_refs.append(dict(blk) if isinstance(blk, dict) else blk)
                options["minimax_refs"] = new_refs
        adjusted.append([embedding, options])
    return adjusted, loaded_resizer


# ---------------------------------------------------------------------------
# Hold-map VAE decode (from the companion pack's Temporal VAE Decode)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _decode_trimmed_temporal(vae, video, starts):
    fsm = vae.first_stage_model
    vae.throw_exception_if_invalid()
    memory_used = vae.memory_used_decode(video.shape, vae.vae_dtype)
    model_management.load_models_gpu([vae.patcher], memory_required=memory_used,
                                     force_full_load=vae.disable_offload)
    with model_management.cuda_device_context(vae.device):
        z = video.to(vae.vae_dtype).to(vae.device)
        latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(z)
        latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(z)
        z = z * latents_std + latents_mean
        chunk_dec = fsm.tokens_chunk_size * fsm.vae_ratio_t
        split_count = int(fsm.token_drop > 0) + 1
        full_shape = fsm.decode_output_shape(z.shape)
        num_keep = len(starts)
        keep_len = min(int(starts[-1]) + 1, full_shape[2])
        output_buffer = torch.empty(
            (full_shape[0], full_shape[1], num_keep, full_shape[3], full_shape[4]),
            dtype=torch.float32, device=model_management.intermediate_device(),
        )
        pad_tokens, num_chunks = fsm._decode_temporal_chunks(z.shape[2])
        if pad_tokens > 0:
            pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
            z = torch.cat([z, pad_z], dim=2)
        dec_overlap = None
        write_pos = 0
        keep_cursor = 0

        def write_part(part):
            nonlocal write_pos, keep_cursor
            part_frames = part.shape[2]
            if part_frames <= 0 or write_pos >= keep_len or keep_cursor >= num_keep:
                return
            copy_frames = min(part_frames, keep_len - write_pos)
            chunk_end = write_pos + copy_frames
            start_keep = keep_cursor
            local_idx = []
            while keep_cursor < num_keep and starts[keep_cursor] < chunk_end:
                local_idx.append(starts[keep_cursor] - write_pos)
                keep_cursor += 1
            if local_idx:
                selected = part[:, :, local_idx, :, :]
                output_buffer[:, :, start_keep:keep_cursor, :, :].copy_(fsm._finalize_pixels(selected))
            write_pos = chunk_end

        for i in range(num_chunks):
            if write_pos >= keep_len or keep_cursor >= num_keep:
                break
            t_start_idx = i * fsm.tokens_chunk_size
            t_end_idx = t_start_idx + fsm.tokens_chunk_size + fsm.token_overlap
            clip_z = z[:, :, t_start_idx:t_end_idx, :, :]
            clip_dec = fsm._adaptive_decode(clip_z)
            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                clip_dec_chunk = clip_dec_chunk[:, :, fsm.frame_pre_padding:, :, :]
                if j == 0:
                    if dec_overlap is not None:
                        clip_dec_chunk = fsm.blend(dec_overlap, clip_dec_chunk, fsm.frame_overlap, dim=-3)
                        dec_overlap = None
                    write_part(clip_dec_chunk)
                else:
                    dec_overlap = clip_dec_chunk.contiguous()
            if i == num_chunks - 1 and dec_overlap is not None and write_pos < keep_len:
                write_part(dec_overlap)
                dec_overlap = None
            del clip_dec, clip_z, clip_dec_chunk
    if keep_cursor != num_keep:
        raise RuntimeError(f"De-Smear hold-map decode recovered {keep_cursor} of {num_keep} frames.")
    images = output_buffer.movedim(1, -1)
    if images.ndim == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


@torch.no_grad()
def _decode_chunked_noncausal(vae, video, starts):
    fsm = vae.first_stage_model
    vae.throw_exception_if_invalid()
    block_t = int(getattr(fsm.decoder, "block", 5))
    frames_per_block = block_t * int(fsm.vae_ratio_t) - int(fsm.decoder.frames_to_trim)
    total_t = int(video.shape[2])
    num_blocks = (total_t + block_t - 1) // block_t
    free_gb = 4.0
    if vae.device.type == "cuda" and torch.cuda.is_available():
        free_gb = model_management.get_free_memory(vae.device) / (1024 ** 3)
    px_area = (int(video.shape[3]) * 16) * (int(video.shape[4]) * 16)
    area_scale = max(0.5, px_area / float(1344 * 768))
    if free_gb >= 5.2 * area_scale:
        core_blocks = 13
    elif free_gb >= 3.8 * area_scale:
        core_blocks = 9
    else:
        core_blocks = 6
    halo_blocks = 0 if num_blocks <= core_blocks else 1
    chunk_max_t = min(total_t, (core_blocks + 2 * halo_blocks) * block_t)
    mem_shape = (video.shape[0], video.shape[1], chunk_max_t, video.shape[3], video.shape[4])
    memory_used = vae.memory_used_decode(mem_shape, vae.vae_dtype)
    model_management.load_models_gpu([vae.patcher], memory_required=memory_used,
                                     force_full_load=vae.disable_offload)
    full_shape = fsm.decode_output_shape(video.shape)
    num_keep = len(starts)
    output_buffer = torch.empty(
        (full_shape[0], full_shape[1], num_keep, full_shape[3], full_shape[4]),
        dtype=torch.float32, device=model_management.intermediate_device(),
    )
    keep_cursor = 0
    with model_management.cuda_device_context(vae.device):
        latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(device=vae.device, dtype=vae.vae_dtype)
        latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(device=vae.device, dtype=vae.vae_dtype)
        for core_b0 in range(0, num_blocks, core_blocks):
            if keep_cursor >= num_keep:
                break
            core_b1 = min(num_blocks, core_b0 + core_blocks)
            core_f0 = core_b0 * frames_per_block
            core_f1 = min(full_shape[2], core_b1 * frames_per_block)
            if starts[keep_cursor] >= core_f1:
                continue
            win_b0 = max(0, core_b0 - halo_blocks)
            win_b1 = min(num_blocks, core_b1 + halo_blocks)
            t0 = win_b0 * block_t
            t1 = min(total_t, win_b1 * block_t)
            win_f0 = win_b0 * frames_per_block
            chunk_z = video[:, :, t0:t1].to(device=vae.device, dtype=vae.vae_dtype)
            chunk_z = chunk_z * latents_std + latents_mean
            for b_idx in range(chunk_z.shape[0]):
                for local_f0, part in fsm.decoder.iter_decode(fsm.post_quant_conv(chunk_z[b_idx:b_idx + 1])):
                    global_f0 = win_f0 + int(local_f0)
                    global_f1 = global_f0 + int(part.shape[2])
                    if global_f1 <= core_f0 or global_f0 >= core_f1:
                        continue
                    local_idx = []
                    start_keep = keep_cursor
                    while keep_cursor < num_keep and starts[keep_cursor] < min(global_f1, core_f1):
                        if starts[keep_cursor] >= max(global_f0, core_f0):
                            local_idx.append(starts[keep_cursor] - global_f0)
                            keep_cursor += 1
                        else:
                            break
                    if local_idx:
                        selected = part[:, :, local_idx, :, :]
                        output_buffer[b_idx:b_idx + 1, :, start_keep:keep_cursor, :, :].copy_(
                            fsm._finalize_pixels(selected)
                        )
            del chunk_z
    if keep_cursor != num_keep:
        raise RuntimeError(f"De-Smear Sol-VAE decode recovered {keep_cursor} of {num_keep} frames.")
    images = output_buffer.movedim(1, -1)
    if images.ndim == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


@torch.no_grad()
def decode_frames_with_hold_map(vae, video, holds):
    starts, cur = [], 0
    for hold in holds:
        starts.append(cur)
        cur += int(hold)
    fsm = getattr(vae, "first_stage_model", None)
    is_noncausal_sol = (
        fsm is not None and bool(getattr(fsm, "noncausal", False))
        and hasattr(fsm, "decoder") and hasattr(fsm.decoder, "iter_decode") and video.shape[2] > 1
    )
    if is_noncausal_sol:
        expected_total = int(fsm.decode_output_shape(video.shape)[2])
        if cur != expected_total:
            raise RuntimeError(f"Hold map sums to {cur} frames, expected {expected_total} from latent.")
        return _decode_chunked_noncausal(vae, video, starts).cpu()
    can_trim = (
        fsm is not None and not getattr(fsm, "noncausal", True)
        and hasattr(fsm, "_decode_temporal_chunks") and hasattr(fsm, "_adaptive_decode")
        and video.shape[2] > 1
    )
    if can_trim:
        expected_total = int(fsm.decode_output_shape(video.shape)[2])
        if cur == expected_total:
            return _decode_trimmed_temporal(vae, video, starts).cpu()
    images = vae.decode(video)
    idx_t = torch.tensor(starts, dtype=torch.long)
    if images.ndim == 5:
        if max(starts, default=0) >= int(images.shape[1]):
            raise RuntimeError(f"Hold map wants frame {max(starts)}, decoded {images.shape[1]}.")
        images = images[:, idx_t]
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    else:
        if max(starts, default=0) >= int(images.shape[0]):
            raise RuntimeError(f"Hold map wants frame {max(starts)}, decoded {images.shape[0]}.")
        images = images[idx_t]
    return images.cpu()


# ---------------------------------------------------------------------------
# Motion mode planning
# ---------------------------------------------------------------------------
def _plan_holds(video, motion_mode):
    world_len = (video.shape[2] - 2) // 5 * 17 + 5
    block_count = (video.shape[2] - 2) // 5 + 1
    mode = str(motion_mode or "auto adaptive 4x (1x/2x/3x/4x)").strip()
    low = mode.lower()
    note = None
    if low in _MOTION_MODES_4X or low in ("auto_adaptive_4x (1x/2x/3x/4x)", "auto_adaptive_4x"):
        block_dilations, _windows, scores, gates = _auto_adaptive_block_dilations(
            video, low_thresh=0.45, mid_thresh=0.65, high_thresh=0.82, max_dilation=4
        )
        holds = []
        for block_idx, dil in enumerate(block_dilations):
            holds.extend([dil] * min(17, world_len - block_idx * 17))
        note = (f"Adaptive detector (2x>={gates[0]}, 3x>={gates[1]}, 4x>={gates[2]}, "
                f"scores={scores}): per-block dilations={block_dilations}.")
        return holds, block_dilations, note
    if low in _MOTION_MODES_3X or low in ("auto_adaptive (1x/2x/3x)", "auto_adaptive_3x"):
        block_dilations, _windows, scores, gates = _auto_adaptive_block_dilations(
            video, low_thresh=0.45, mid_thresh=None, high_thresh=0.75, max_dilation=3
        )
        holds = []
        for block_idx, dil in enumerate(block_dilations):
            holds.extend([dil] * min(17, world_len - block_idx * 17))
        note = (f"Adaptive detector (2x>={gates[0]}, 3x>={gates[1]}, scores={scores}): "
                f"per-block dilations={block_dilations}.")
        return holds, block_dilations, note
    if low.startswith("auto ") or low.startswith("auto_"):
        tail = mode.replace("_", " ").split()[-1]
        dilation = int(tail.rstrip("x"))
        windows, scores, gate = _auto_motion_windows(video, abs_thresh=0.45)
        holds = _block_holds(world_len, windows, dilation) if dilation > 1 else [1] * world_len
        block_dilations = [holds[min(b * 17, world_len - 1)] for b in range(block_count)]
        note = (f"Auto detector (gate={gate}, dilation={dilation}, scores={scores}): "
                + (f"selected {windows}." if windows else "no high-motion blocks detected (1x passthrough)."))
        return holds, block_dilations, note
    if low.startswith("full ") or low.startswith("full_"):
        tail = mode.replace("_", " ").split()[-1]
        dilation = int(tail.rstrip("x"))
        return [dilation] * world_len, [dilation] * block_count, f"Full clip {dilation}x temporal expansion."
    raise ValueError(f"Unknown de-smear motion mode: {motion_mode!r}")


def _pass2_tail(refine_steps, sigmas):
    steps = max(1, int(round(float(refine_steps or 2))))
    dtype = getattr(sigmas, "dtype", torch.float32)
    device = getattr(sigmas, "device", torch.device("cpu"))
    if steps == 1:
        vals = [0.75, 0.0]
    elif steps == 2:
        vals = [0.80, 0.42, 0.0]
    else:
        return torch.linspace(0.80, 0.0, steps + 1, dtype=dtype, device=device)
    return torch.tensor(vals, dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# Entry point used by h3_plus.render
# ---------------------------------------------------------------------------
@torch.no_grad()
def desmear_render(model, positive, noise, sampler, sigmas, vae, latent,
                   checkpoint_name, motion_mode="auto adaptive 4x (1x/2x/3x/4x)",
                   refine_steps=2, latent_sharpen=0.0, on_step=None):
    """Latent de-smear repair. Returns decoded frames on the original clock, or
    None when the clip is calm (1x passthrough), so the caller can fall back to
    the normal decode."""
    from .h3_plus import sample_once, _fresh_noise

    video = _video(latent)
    src_audio = _audio(latent)
    world_len = (video.shape[2] - 2) // 5 * 17 + 5
    holds, block_dilations, detector_note = _plan_holds(video, motion_mode)
    if not any(int(h) > 1 for h in holds):
        log.info("H3-TED De-Smear: calm 1x clip; pass skipped. %s",
                 detector_note or "")
        return None

    checkpoint_path = resolve_temporal_checkpoint(checkpoint_name)
    if not checkpoint_path:
        raise RuntimeError(
            "H3-TED: de-smear is enabled but no temporal upscaler checkpoint "
            "was found. Put a temporal upscaler .safetensors (e.g. "
            "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors, or a "
            "V2/V1/other drop-in version) in ComfyUI/models/h3_temporal_models/ "
            "(or pick another model in the De-smear model selector) and refresh."
        )

    holds_json = json.dumps({"world_len": world_len, "holds": holds})
    output, _, used, _ = _timeline.insert_temporal_latent({"samples": video}, holds_json)
    holds = json.loads(used)["holds"]
    _, expanded, _, _, _ = _timeline.temporal_insert_map(holds)
    video_mask, audio_mask = output["noise_mask"].unbind()
    if src_audio is not None:
        exp_vid, exp_aud = output["samples"].unbind()
        stretched_audio = _stretch_audio_latent(src_audio, holds, exp_aud.shape[-1]).to(exp_aud)
        output["samples"] = NestedTensor((exp_vid, stretched_audio))
    output["noise_mask"] = NestedTensor((video_mask, torch.zeros_like(audio_mask)))

    device = model_management.get_torch_device()
    loaded_resizer = load_resizer(checkpoint_path, device)
    output["samples"], base_video, eff_4x = _block_initialize(
        video, output, checkpoint_path, block_dilations, world_len,
        loaded_resizer=loaded_resizer, four_x_method="auto",
    )
    _apply_block_mask(base_video, output, holds)
    if float(latent_sharpen or 0.0) > 1e-6:
        out_vid, out_aud = output["samples"].unbind()
        out_vid = _latent_norm_preserving_unsharp(out_vid, strength=float(latent_sharpen))
        output["samples"] = NestedTensor((out_vid, out_aud))

    adjusted, loaded_resizer = _remap_conditioning(
        positive, video, holds, world_len, expanded, checkpoint_path, device,
        loaded_resizer, four_x_method="auto",
    )

    # Crop Pass 2 to the active motion burst (+ 1 untouched anchor block each side).
    # Cropping is purely a speed-up; skip it when timing-bearing conditioning
    # (motion clock curves, timed-text beats, older motion-context audio anchors)
    # would need rebasing we do not do here.
    allow_crop = True
    for _embedding, _meta in positive:
        if not isinstance(_meta, dict):
            continue
        if _meta.get("minimax_time_warp") or _meta.get("minimax_text_beats"):
            allow_crop = False
            break
        for _blk in (_meta.get("minimax_refs") or []):
            if isinstance(_blk, dict) and _blk.get("minimax_mc_audio_end_frame") is not None:
                allow_crop = False
                break
        if not allow_crop:
            break
    full_vid, full_aud = output["samples"].unbind()
    full_vid_mask, full_aud_mask = output["noise_mask"].unbind()
    t_full = int(full_vid.shape[2])
    active_tokens = (full_vid_mask.amax(dim=(0, 1, 3, 4)) > 0).nonzero(as_tuple=False).flatten().tolist()
    crop_plan = None
    work_latent = output
    work_conditioning = adjusted
    if allow_crop and active_tokens and t_full >= 7 and (t_full - 2) % 5 == 0:
        if float(full_aud_mask.abs().max().item()) <= 0.0:
            num_complete_blocks = (t_full - 2) // 5
            active_blocks = sorted({tok // 5 for tok in active_tokens})
            merged_runs = []
            for blk in active_blocks:
                if merged_runs and merged_runs[-1][1] == blk:
                    merged_runs[-1][1] = blk + 1
                else:
                    merged_runs.append([blk, blk + 1])
            t0 = 5 * max(0, merged_runs[0][0] - 1)
            m_end = min(num_complete_blocks, merged_runs[-1][1] + 1)
            t1 = 5 * m_end + 2
            if not (t0 == 0 and t1 == t_full):
                f0 = _timeline._tok_start_frame(t0)
                f1 = _timeline._tok_start_frame(t1)
                f_full = _timeline._tok_start_frame(t_full)
                a_full = int(full_aud.shape[-1])
                a0 = int(round(f0 * a_full / f_full))
                crop_aud_len = _timeline._audio_latent_t(f1 - f0)
                a1 = min(a_full, a0 + crop_aud_len)
                a0 = max(0, a1 - crop_aud_len)
                if a1 > a0:
                    cropped = dict(output)
                    cropped["samples"] = NestedTensor((full_vid[:, :, t0:t1].clone(),
                                                       full_aud[..., a0:a1].clone()))
                    cropped["noise_mask"] = NestedTensor((full_vid_mask[:, :, t0:t1].clone(),
                                                          full_aud_mask[..., a0:a1].clone()))
                    work_latent = cropped
                    work_conditioning = _slice_h3_conditioning_for_crop(adjusted, f0, f1, a0, a1)
                    crop_plan = {"t0": t0, "t1": t1, "write_runs": merged_runs}

    steps = max(1, int(round(float(refine_steps or 2))))
    tail = _pass2_tail(steps, sigmas)
    log.info(
        "H3-TED De-Smear: %s expanded %df -> %df (%s), %d-step repair on %s; "
        "latent_sharpen=%.2f.",
        detector_note or "motion plan", world_len, expanded,
        ("native 4x" if (4 in block_dilations and eff_4x == "native_4x") else
         "cascaded 2x2" if 4 in block_dilations else "1x/2x/3x"),
        steps,
        (f"cropped tokens [{crop_plan['t0']}:{crop_plan['t1']}] of {t_full}" if crop_plan
         else f"full {t_full} tokens"),
        float(latent_sharpen or 0.0),
    )
    sampled = sample_once(model, work_conditioning, _fresh_noise(noise, 37),
                          sampler, tail, work_latent, on_step=on_step)
    crop_raw = sampled["samples"]
    crop_vid = crop_raw.unbind()[0] if isinstance(crop_raw, NestedTensor) else crop_raw
    if crop_plan:
        t0, t1 = crop_plan["t0"], crop_plan["t1"]
        if int(crop_vid.shape[2]) != (t1 - t0):
            raise RuntimeError(
                f"De-Smear repair returned {crop_vid.shape[2]} tokens for crop [{t0}:{t1}]."
            )
        stitched = full_vid.clone()
        for u, v in crop_plan["write_runs"]:
            w0 = 5 * int(u)
            w1 = min(t_full, 5 * int(v))
            dst = stitched[:, :, w0:w1]
            src = crop_vid[:, :, w0 - t0:w1 - t0].to(device=dst.device, dtype=dst.dtype)
            mask = full_vid_mask[:, :, w0:w1].to(device=dst.device)
            stitched[:, :, w0:w1] = torch.where(mask > 0, src, dst)
        merged_video = stitched
    else:
        merged_video = crop_vid

    frames = decode_frames_with_hold_map(vae, merged_video, holds)
    if int(frames.shape[0]) != world_len:
        log.warning("H3-TED De-Smear: hold-map decode yielded %d frames vs %d "
                    "expected; keeping what decoded.", int(frames.shape[0]), world_len)
    del loaded_resizer
    return frames
