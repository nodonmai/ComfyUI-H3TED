"""H3-TED: internal render path + four adapted packs.

This module is the only NEW behaviour in this pack.  The director node itself is
a copy of H3 Studio; when ``model``, ``sampler``, ``sigmas`` and ``noise`` are
all wired the node samples and decodes here, then optionally applies:

* AnimeCadence  -- hold decoded frames on ones/twos/threes/fours/adaptive/auto,
                   aligned to H3's latent token grid when asked (port of the
                   cadence planner from ComfyUI-H3-AnimeCadence)
* RelayHires    -- upscale pass-1 frames, re-encode, short low-sigma detail pass
                   (adaptation of H3RelayHires; no AnimeSR weights / no taeh3)
* ResCascade    -- resize the latent part-way through the schedule and keep
                   sampling (adaptation of H3ResSwitch)
* FastDerope    -- motion gate, temporal smear, short re-render, feathered splice
                   (adaptation of FastDerope's gate + smear + splice)
* De-Smear      -- latent-space temporal repair (optional 4x temporal upscaler
                   checkpoint) + short windowed repair pass + hold-map decode;
                   lives in h3_desmear.py and is imported only when enabled

The four ports are deliberately faithful to the *behaviour* rather than a 1:1
copy: they use no extra models or custom nodes, only core ComfyUI sampling and
the two H3 VAEs that the director already takes.  The extras of each pack
(AnimeSR/LBH weights, camera warp, freeze/static maps, drawing recovery, ...)
are intentionally not included.

Nothing here is imported unless the node actually runs an internal render, so a
plain H3 Studio graph never pays for it.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.nested_tensor
import comfy.sample
import comfy.utils

log = logging.getLogger("H3-TED")

try:  # OpenCV is optional; the gate has a pure-torch fallback
    import cv2
except Exception:  # pragma: no cover - depends on the install
    cv2 = None


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _snap32(v):
    return max(32, int(round(float(v) / 32.0)) * 32)


def resize_frames(frames, width, height, mode="bicubic"):
    """IMAGE [T,H,W,C] -> [T,height,width,C] with an aspect-preserving resample.

    Torch has no lanczos kernel, so that name maps to bicubic.  Kept as a
    straight resample (no crop): the target always comes from the rendered
    canvas, which already has the right aspect.
    """
    if mode == "lanczos":
        mode = "bicubic"
    t = frames.movedim(-1, 1).float()
    kw = {}
    if mode in ("bicubic", "bilinear", "linear"):
        kw["align_corners"] = False
    t = F.interpolate(t, size=(int(height), int(width)), mode=mode, **kw)
    return t.movedim(1, -1).clamp(0.0, 1.0)


def _decode_video(vae, latent):
    import nodes  # core VAEDecode (legacy class with a plain decode method)
    return nodes.VAEDecode().decode(vae, latent)[0]


def _decode_audio(audio_vae, latent):
    from comfy_extras.nodes_audio import vae_decode_audio
    return vae_decode_audio(audio_vae, latent)


def _empty_noise():
    from comfy_extras.nodes_custom_sampler import Noise_EmptyNoise
    return Noise_EmptyNoise()


def _fresh_noise(noise, offset=1):
    """A random noise object derived from the user's noise seed.

    A detail/re-render pass wants fresh gaussian noise even if the user wired a
    DisableNoise to the first pass.  Falls back to the supplied object when the
    seed is not readable.
    """
    try:
        from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
        seed = int(getattr(noise, "seed", 0)) + int(offset)
        return Noise_RandomNoise(seed & 0xFFFFFFFFFFFFFFFF)
    except Exception:
        return noise


class _RenderProgress:
    """One monotonic progress bar covering every internal render stage.

    ComfyUI's global ProgressBar hook turns update_absolute() calls into the
    same websocket progress / progress_state events a stock sampler emits, so
    the editor's RUN bar tracks internal renders too.  Units are allocated up
    front (sampling steps + optional passes + decode) and clamped so progress
    can never jump backwards between stages.
    """

    def __init__(self, total_units):
        self.total = max(1, int(round(total_units)))
        self.done = 0
        self.pbar = None
        try:
            if comfy.utils.PROGRESS_BAR_ENABLED:
                self.pbar = comfy.utils.ProgressBar(self.total)
                self.pbar.update_absolute(0, self.total)
        except Exception:
            self.pbar = None

    def update(self, units):
        try:
            val = int(max(0, min(self.total, round(float(units)))))
        except Exception:
            return
        if val < self.done:
            return
        self.done = val
        if self.pbar is not None:
            try:
                self.pbar.update_absolute(val, self.total)
            except Exception:
                pass

    def finish(self):
        self.update(self.total)


def _stage_cb(progress, base, span):
    """Map one sampling pass's (step, total) callback onto a progress range."""
    if progress is None:
        return None
    base = float(base)
    span = max(0.0, float(span))

    def cb(step, total_steps):
        try:
            denom = float(total_steps) if total_steps else 1.0
            frac = max(0.0, min(1.0, float(step) / max(1.0, denom)))
        except Exception:
            frac = 0.0
        progress.update(base + span * frac)
    return cb


def sample_once(model, positive, noise, sampler, sigmas, latent, on_step=None):
    """One SamplerCustomAdvanced-equivalent pass.

    Mirrors the core node: fixes empty channels, honours a latent noise mask,
    runs the guider and returns a latent dict with the processed samples --
    already in the clean (x0) convention because ``Guider.sample`` inverse-scales
    at the last sigma.  ``on_step(step, total_steps)`` forwards real sampler
    progress to the internal render's overall progress bar.
    """
    from comfy_extras.nodes_custom_sampler import Guider_Basic

    guider = Guider_Basic(model)
    guider.set_conds(positive)

    latent = dict(latent)
    latent_image = latent["samples"]
    latent_image = comfy.sample.fix_empty_latent_channels(
        guider.model_patcher, latent_image,
        latent.get("downscale_ratio_spacial"),
        latent.get("downscale_ratio_temporal"))
    latent["samples"] = latent_image

    noise_mask = latent.get("noise_mask")
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

    def _cb(step, x0, x, total_steps):
        if on_step is not None:
            try:
                on_step(step + 1, total_steps)
            except Exception:
                pass

    samples = guider.sample(
        noise.generate_noise(latent), latent_image, sampler, sigmas,
        denoise_mask=noise_mask, callback=(_cb if on_step is not None else None),
        disable_pbar=disable_pbar, seed=int(getattr(noise, "seed", 0)))
    samples = samples.to(mm.intermediate_device())

    out = dict(latent)
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


def _detail_sigmas(sigmas, start, steps):
    """A short linear schedule ``start -> 0`` with exactly ``steps`` steps.

    RelayHires does the same (``torch.linspace(sigma_start, 0.0, steps + 1)``):
    the detail pass is a redraw of the upscaled init, not a continuation of the
    main schedule.
    """
    n = max(1, int(steps))
    s0 = max(0.02, min(0.98, float(start)))
    return torch.linspace(s0, 0.0, n + 1,
                          dtype=sigmas.dtype, device=sigmas.device)


def _pin_audio_mask(samples):
    """Denoise mask that keeps the audio stream clean during a video-only pass.

    Same trick RelayHires uses: the video stream gets a 1 mask, the audio stream
    a 0 mask, so the model hears clean audio while only the picture is redrawn.
    """
    if not getattr(samples, "is_nested", False):
        return None
    parts = list(samples.unbind())
    if len(parts) < 2:
        return None
    masks = [torch.ones_like(parts[0][:1, :1])]
    for p in parts[1:]:
        masks.append(torch.zeros_like(p[:1]))
    return comfy.nested_tensor.NestedTensor(tuple(masks))


def _fit_keyframes(positive, size):
    """Drop keyframe latents that no longer match a resized pass.

    Image-to-video conditioning carries its start/end frame as a latent sized
    for pass 1.  A pass at a different latent size cannot pack it, so the
    refined frames (which already contain it) win.  Same rule as RelayHires.
    """
    out, dropped = [], 0
    for entry in positive:
        c, d = entry[0], entry[1]
        kfs = d.get("minimax_keyframes") if isinstance(d, dict) else None
        if kfs:
            keep = [k for k in kfs
                    if k.get("latent") is None
                    or tuple(k["latent"].shape[-2:]) == tuple(size)]
            dropped += len(kfs) - len(keep)
            d = dict(d)
            if keep:
                d["minimax_keyframes"] = keep
            else:
                d.pop("minimax_keyframes", None)
        out.append([c, d])
    if dropped:
        log.info("H3-TED: dropped %d keyframe(s) that do not fit the "
                 "resized pass.", dropped)
    return out


# ---------------------------------------------------------------------------
# ResCascade: resize the latent part-way through the schedule
# ---------------------------------------------------------------------------
def _resize_latent_video(samples, scale):
    """Resize the H,W of the video stream of a nested latent, keep audio."""
    nested = getattr(samples, "is_nested", False)
    parts = list(samples.unbind()) if nested else [samples]
    video = parts[0]
    b, c, t, h, w = video.shape
    nh = max(2, int(round(h * float(scale) / 2.0)) * 2)
    nw = max(2, int(round(w * float(scale) / 2.0)) * 2)
    if (nh, nw) == (h, w):
        return samples
    v = video.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
    v = F.interpolate(v, size=(nh, nw), mode="bicubic", align_corners=False)
    v = v.reshape(b, t, c, nh, nw).permute(0, 2, 1, 3, 4).to(video.dtype)
    parts[0] = v
    log.info("H3-TED ResCascade: video latent %dx%d -> %dx%d.",
             w, h, nw, nh)
    if not nested:
        return parts[0]
    return comfy.nested_tensor.NestedTensor(tuple(parts))


def cascade_render(model, positive, noise, sampler, sigmas, latent,
                   split, scale, progress=None, progress_base=0, progress_span=0):
    """Run the schedule in two stages, resizing the latent between them.

    The first stage stops at sigma s and hands back the sample already divided
    by (1 - s) (CONST flow inverse scaling, exactly like ResSwitch's "output").
    The second stage starts at the same s with empty noise: noise_scaling puts
    it back at x_s, so the trajectory carries on without a jump.  Only the
    video stream is resized; audio is resolution-independent.
    """
    n = int(sigmas.shape[-1])
    steps = n - 1
    if steps < 2:
        return sample_once(model, positive, noise, sampler, sigmas, latent,
                           on_step=_stage_cb(progress, progress_base, progress_span))

    k = max(1, min(steps - 1, int(round(steps * float(split)))))
    s_k = float(sigmas[k])
    if s_k <= 1e-4 or s_k >= 0.999:
        return sample_once(model, positive, noise, sampler, sigmas, latent,
                           on_step=_stage_cb(progress, progress_base, progress_span))

    log.info("H3-TED ResCascade: split at step %d/%d (sigma %.3f), "
             "resize latent x%.2f.", k, steps, s_k, float(scale))

    span1 = progress_span * (float(k) / float(steps))
    span2 = progress_span - span1
    out1 = sample_once(model, positive, noise, sampler, sigmas[:k + 1], latent,
                       on_step=_stage_cb(progress, progress_base, span1))
    resized = _resize_latent_video(out1["samples"], scale)
    stage = dict(out1)
    stage["samples"] = resized

    # keyframe latents were sized for pass 1; drop the ones that no longer fit
    video = list(resized.unbind())[0] if resized.is_nested else resized
    fitted = _fit_keyframes(positive, video.shape[-2:])

    return sample_once(model, fitted, _empty_noise(), sampler,
                       sigmas[k:], stage,
                       on_step=_stage_cb(progress, progress_base + span1, span2))


# ---------------------------------------------------------------------------
# RelayHires: upscale frames, re-encode, short low-sigma detail pass
# ---------------------------------------------------------------------------
def relay_hires_render(model, positive, noise, sampler, sigmas, vae, latent,
                       frames, scale, sigma_start, steps, on_step=None):
    """Upscale the pass-1 frames and let H3 redraw only the detail.

    ``frames`` is the decoded pass-1 clip.  Resize it, encode it at the target
    size, keep the pass-1 audio stream pinned, and run a short pass from
    ``sigma_start``.  Keyframes encoded for the old canvas are dropped (the
    upscaled frames already carry them).
    """
    h, w = frames.shape[1], frames.shape[2]
    tw = _snap32(w * float(scale))
    th = _snap32(h * float(scale))
    if (tw, th) == (w, h):
        log.info("H3-TED RelayHires: scale %.2f is a no-op at %dx%d; "
                 "detail pass skipped.", float(scale), w, h)
        return None, frames
    up = resize_frames(frames, tw, th, mode="bicubic")
    video = vae.encode(up)

    samples = latent.get("samples")
    if samples is not None and getattr(samples, "is_nested", False):
        audio = list(samples.unbind())[-1].to(video.device, video.dtype)
        new_samples = comfy.nested_tensor.NestedTensor((video, audio))
    else:
        new_samples = comfy.nested_tensor.NestedTensor((video,))
    new_latent = dict(latent)
    new_latent.pop("noise_mask", None)
    new_latent["samples"] = new_samples
    mask = _pin_audio_mask(new_samples)
    if mask is not None:
        new_latent["noise_mask"] = mask

    fitted = _fit_keyframes(positive, video.shape[-2:])
    tail = _detail_sigmas(sigmas, sigma_start, steps)
    log.info("H3-TED RelayHires: %dx%d -> %dx%d, %d-step detail pass "
             "from sigma %.3f.", w, h, tw, th, len(tail) - 1, float(tail[0]))
    out = sample_once(model, fitted, _fresh_noise(noise, 11), sampler,
                      tail, new_latent, on_step=on_step)
    return out, _decode_video(vae, out)


# ---------------------------------------------------------------------------
# FastDerope: motion gate + temporal smear + short re-render + splice
# ---------------------------------------------------------------------------
def _runs(mask):
    out, start = [], None
    vals = list(mask) + [False]
    for i, m in enumerate(vals):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - start))
            start = None
    return out


def _pixdiff_measure(frames):
    """Pure-torch motion proxy: top-2% grey change between frames.

    Units are not optical-flow frame widths; the threshold then behaves as a
    grey-change per 4-frame window instead.  Used only when cv2 is missing.
    """
    g = frames[..., :3].float().mean(-1)  # [T,H,W]
    n, h, w = g.shape
    if w > 192:
        h2 = max(8, int(round(h * 192.0 / w)))
        g = F.interpolate(g[:, None], size=(h2, 192), mode="area")[:, 0]
    speed = torch.zeros(n, dtype=torch.float32)
    cut = torch.zeros(n, dtype=torch.bool)
    for i in range(1, n):
        a, b = g[i - 1].flatten(), g[i].flatten()
        am, bm = a - a.mean(), b - b.mean()
        denom = (am.norm() * bm.norm()).clamp_min(1e-6)
        corr = float((am * bm).sum() / denom)
        d = (g[i] - g[i - 1]).abs().flatten()
        k = max(1, int(d.numel() * 0.02))
        val = float(d.topk(k).values.mean())
        if corr < 0.35 or val > 0.5:
            cut[i] = True
        else:
            speed[i] = val
    return speed, cut


def _cv2_measure(frames):
    """Dense-flow measure (ported from FastDerope's motion_gate.measure)."""
    import numpy as np

    out_g = []
    for f in frames:
        a = np.asarray(f)
        if a.dtype != np.uint8:
            a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        h, w = a.shape[:2]
        a = cv2.resize(a, (256, max(8, int(round(h * 256.0 / w)))),
                       interpolation=cv2.INTER_AREA)
        out_g.append(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY))
    n = len(out_g)
    speed = np.zeros(n, np.float32)
    cut = np.zeros(n, bool)
    hist = [cv2.calcHist([x], [0], None, [32], [0, 256]).ravel() for x in out_g]
    hist = [h / (h.sum() + 1e-6) for h in hist]
    for i in range(1, n):
        a, b = out_g[i - 1], out_g[i]
        hd = 0.5 * np.abs(hist[i] - hist[i - 1]).sum()
        corr = np.corrcoef(a.ravel().astype(np.float32),
                           b.ravel().astype(np.float32))[0, 1]
        if hd > 0.35 or corr < 0.35:
            cut[i] = True
            continue
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 5, 1.1, 0)
        flow -= np.median(flow.reshape(-1, 2), axis=0)
        mag = np.linalg.norm(flow, axis=2)
        speed[i] = float(np.percentile(mag, 98)) / a.shape[1]
    cand = np.where(cut)[0]
    for i in cand:
        if np.any((np.abs(cand - i) <= 3) & (cand != i)):
            cut[i] = False
            speed[i] = max(speed[i], 0.06)
    return torch.from_numpy(speed), torch.from_numpy(cut)


def _hot_frames(speed, cut, thr, min_windows, margin):
    s = speed.clone()
    s[cut] = 0.0
    n = int(s.numel())
    hot = torch.zeros(n, dtype=torch.bool)
    if n < 4:
        return hot
    w = F.conv1d(s.view(1, 1, -1),
                 torch.ones(1, 1, 4, dtype=s.dtype), padding=0).view(-1)
    for a, ln in _runs((w > float(thr)).tolist()):
        if ln >= int(min_windows):
            hot[a:a + ln + 3] = True
    if margin and hot.any():
        idx = torch.where(hot)[0].tolist()
        for i in idx:
            hot[max(0, i - int(margin)):min(n, i + int(margin) + 1)] = True
    return hot


def _measure_motion(frames, threshold, min_windows=5, margin=4):
    if cv2 is not None:
        try:
            speed, cut = _cv2_measure(frames.detach().cpu())
        except Exception as exc:  # a cv2 build without Farneback, etc.
            log.warning("H3-TED FastDerope: OpenCV measure failed (%s); "
                        "using the pure-torch fallback.", exc)
            speed, cut = _pixdiff_measure(frames)
    else:
        speed, cut = _pixdiff_measure(frames)
    return _hot_frames(speed, cut, threshold, min_windows, margin)


def _smear(frames, hot, feather):
    """Temporal smear over hot frames + a feathered per-frame splice weight."""
    t = frames.shape[0]
    smeared = frames.clone()
    idx = torch.where(hot)[0].tolist()
    for i in idx:
        a, b = max(0, i - 1), min(t, i + 2)
        smeared[i] = frames[a:b].float().mean(0)
    weight = hot.float()
    if feather and t > 1:
        k = 2 * int(feather) + 1
        kernel = torch.ones(1, 1, k, dtype=weight.dtype) / float(k)
        weight = F.conv1d(weight.view(1, 1, -1), kernel,
                          padding=int(feather)).view(-1).clamp(0.0, 1.0)
    return smeared, weight


def derope_render(model, positive, noise, sampler, sigmas, vae, latent,
                  frames, threshold, sigma_start, steps, feather, on_step=None):
    """Gate, smear, re-render and splice fast-motion frames.

    The whole clip is re-rendered at low sigma on the smeared init (a segment
    crop would have to satisfy H3's 17k+5 frame grid and drag its own audio
    context along); only the gated frames are spliced back, with a feathered
    edge so the join does not pop.
    """
    hot = _measure_motion(frames, threshold)
    n_hot = int(hot.sum())
    if n_hot == 0:
        log.info("H3-TED FastDerope: no sustained fast motion above "
                 "%.3f; pass skipped.", float(threshold))
        return frames

    runs = _runs(hot.tolist())
    log.info("H3-TED FastDerope: %d hot frame(s) in %d run(s) %s; "
             "smear + %d-step re-render + %d-frame feather.",
             n_hot, len(runs), runs[:8], int(steps), int(feather))

    smeared, weight = _smear(frames, hot, feather)
    video = vae.encode(smeared)
    samples = latent.get("samples")
    if samples is not None and getattr(samples, "is_nested", False):
        audio = list(samples.unbind())[-1].to(video.device, video.dtype)
        new_samples = comfy.nested_tensor.NestedTensor((video, audio))
    else:
        new_samples = comfy.nested_tensor.NestedTensor((video,))
    new_latent = dict(latent)
    new_latent.pop("noise_mask", None)
    new_latent["samples"] = new_samples
    mask = _pin_audio_mask(new_samples)
    if mask is not None:
        new_latent["noise_mask"] = mask

    fitted = _fit_keyframes(positive, video.shape[-2:])
    tail = _detail_sigmas(sigmas, sigma_start, steps)
    out = sample_once(model, fitted, _fresh_noise(noise, 23), sampler,
                      tail, new_latent, on_step=on_step)
    redrawn = _decode_video(vae, out)
    if redrawn.shape[0] != frames.shape[0]:
        # decode lengths should match; never crash the clip over it
        log.warning("H3-TED FastDerope: re-render decoded %d frames "
                    "vs %d; splice skipped.",
                    redrawn.shape[0], frames.shape[0])
        return frames
    w = weight.to(frames.device).view(-1, 1, 1, 1)
    return (frames.float() * (1.0 - w) + redrawn.float() * w).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# AnimeCadence: hold decoded frames on ones/twos/threes/fours/auto/adaptive
# ---------------------------------------------------------------------------
def _gray_small(images, size=128):
    t, h, w = images.shape[:3]
    s = size / max(h, w)
    hh, ww = max(8, int(h * s)), max(8, int(w * s))
    out = torch.empty((t, hh, ww), dtype=images.dtype, device=images.device)
    for a in range(0, t, 32):
        c = images[a:a + 32, ..., :3].mean(-1)[:, None]
        out[a:a + c.shape[0]] = F.interpolate(c, size=(hh, ww), mode="area")[:, 0]
    return out


def _region_diff(a, b, q=0.9):
    d = (a - b).abs().flatten()
    k = max(1, int(d.numel() * (1.0 - q)))
    return d.topk(k).values.mean().item()


def _sharpness(images, size=384):
    t, h, w = images.shape[:3]
    s = min(1.0, size / max(h, w))
    hh, ww = (int(h * s), int(w * s)) if s < 1.0 else (h, w)
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                     dtype=images.dtype, device=images.device)[None, None]
    out = torch.empty((t,), dtype=images.dtype, device=images.device)
    for a in range(0, t, 32):
        c = images[a:a + 32, ..., :3].mean(-1)[:, None]
        if s < 1.0:
            c = F.interpolate(c, size=(hh, ww), mode="area")
        out[a:a + c.shape[0]] = F.conv2d(c, k).flatten(1).var(dim=1)
    return out


def _token_twos_starts(t):
    """Twos aligned to H3's latent token grid (17k+5 frames, tokens 1,4,4,4,4)."""
    starts = [0]
    for f in range(3, t):
        if f % 17 % 2 == 1:
            starts.append(f)
    return starts


def _token_fours_starts(t):
    """One drawing per H3 latent token: [0-4],[5-8],[9-12],[13-16],[17-21]..."""
    return [0] + [f for f in range(5, t) if f % 17 in (0, 5, 9, 13)]


def _detect_cuts(frames, hist_thr=0.32, corr_thr=0.38):
    """Shot-cut flags, ported from AnimeCadence's camera.detect_cuts."""
    t = int(frames.shape[0])
    cuts = [False] * t
    if t < 2:
        return cuts
    if cv2 is None:
        g = frames[..., :3].float().mean(-1)
        for i in range(1, t):
            if float((g[i] - g[i - 1]).abs().mean()) > 0.22:
                cuts[i] = True
        return cuts
    import numpy as np
    f = frames[..., :3].detach().float().cpu().numpy()
    small = [cv2.resize((np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8),
                        (192, 108), interpolation=cv2.INTER_AREA) for x in f]
    gray = [cv2.cvtColor(s, cv2.COLOR_RGB2GRAY).astype(np.float32) for s in small]
    hists = []
    for s in small:
        h = np.concatenate([cv2.calcHist([s], [c], None, [24], [0, 256]).ravel()
                            for c in range(3)])
        hists.append(h / (h.sum() + 1e-6))
    flags = [False] * t
    for i in range(1, t):
        hd = 0.5 * float(np.abs(hists[i] - hists[i - 1]).sum())
        a, b = gray[i - 1].ravel(), gray[i].ravel()
        sa, sb = a.std(), b.std()
        corr = float(np.corrcoef(a, b)[0, 1]) if sa > 1e-3 and sb > 1e-3 else 1.0
        if hd > hist_thr or corr < corr_thr:
            flags[i] = True
    cand = [i for i, v in enumerate(flags) if v]
    for c in cand:
        if sum(1 for o in cand if o != c and abs(o - c) <= 2) >= 2:
            flags[c] = False
    return flags


def _auto_starts(d, n_opts=(2, 3), switch=4.0, cut=8.0):
    """Viterbi cadence choice (ported from AnimeCadence cadence.py)."""
    t = len(d)
    if t < 3:
        return list(range(t))
    states = [(n, o) for n in n_opts for o in range(n)]
    s = sorted(d[1:])
    hi = s[int(0.9 * (len(s) - 1))]
    moving = [x for x in s if x > 0.3 * hi]
    ref = max(moving[len(moving) // 2] if moving else hi, 1e-3)
    inf = float("inf")
    cost = [0.0 if (0 - o) % n == 0 else inf for n, o in states]
    back = []
    for i in range(1, t):
        source_boundary = (d[i - 1] < 0.15 * ref and d[i] > 0.5 * ref
                           if i > 1 else False)
        sw = 0.0 if d[i] > cut * ref or source_boundary else switch * ref
        b = min(range(len(states)), key=lambda j: cost[j])
        new, bp = [], []
        for j, (n, o) in enumerate(states):
            c, src = (cost[j], j) if cost[j] <= cost[b] + sw else (cost[b] + sw, b)
            if (i - o) % n != 0:
                c += d[i] * (1.25 if n == 3 else 1.0)
            new.append(c)
            bp.append(src)
        cost = new
        back.append(bp)
    i = min(range(len(states)), key=lambda k: cost[k])
    path = [i]
    for i in range(t - 1, 0, -1):
        i = back[i - 1][i]
        path.append(i)
    path.reverse()
    starts = [i for i in range(t)
              if (i - states[path[i]][1]) % states[path[i]][0] == 0 or i == 0]
    out = [starts[0]]
    for v, nxt in zip(starts[1:], starts[2:] + [t]):
        if nxt - v == 1 and v - out[-1] <= 3 and d[v] <= cut * ref and nxt < t:
            continue
        out.append(v)
    return out


def _plan_holds(images, mode="twos", min_hold=2, max_hold=4,
                sensitivity=1.0, offset=0, cuts=None):
    t = images.shape[0]
    if mode == "ones":
        return list(range(t))
    cut_pts = [i for i in range(1, t) if cuts is not None and cuts[i]]
    bounds = [0] + cut_pts + [t]
    if mode in ("twos", "threes", "fours"):
        n = {"twos": 2, "threes": 3, "fours": 4}[mode]
        starts = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            ph = offset % n if a == 0 else 0
            st = list(range(a + ph, b, n))
            if not st or st[0] != a:
                st = [a] + st
            starts.extend(st)
        return starts
    if mode == "h3_token_twos":
        starts = _token_twos_starts(t)
    elif mode == "h3_token_fours":
        starts = _token_fours_starts(t)
    elif mode == "auto":
        g = _gray_small(images)
        d = [0.0] + [_region_diff(g[i], g[i - 1]) for i in range(1, t)]
        if not cut_pts:
            return _auto_starts(d)
        starts = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg = [0.0] + list(d[a + 1:b])
            starts.extend(a + x for x in _auto_starts(seg))
    else:  # adaptive: new drawing once the picture has moved far enough
        g = _gray_small(images)
        steps = torch.tensor([_region_diff(g[i], g[i - 1])
                              for i in range(1, t)]) if t > 1 else torch.zeros(1)
        hi = (torch.quantile(steps, 0.9).item()
              if steps.numel() > 3 else steps.max().item())
        moving = steps[steps > 0.3 * hi]
        ref = moving.median().item() if moving.numel() else hi
        thr = max(ref * 1.2 / max(sensitivity, 1e-3), 1.5 / 255)
        cut_set = set(cut_pts)
        starts, last = [0], 0
        for i in range(1, t):
            if i in cut_set:
                starts.append(i)
                last = i
                continue
            held = i - last
            if held < min_hold:
                continue
            if held >= max_hold or _region_diff(g[i], g[last]) > thr:
                starts.append(i)
                last = i
    if cut_pts:
        starts = sorted(set(starts) | set(cut_pts))
    return starts


def _pick_holds(t, starts, pick, sharp, cuts):
    bounds = list(starts) + [t]
    chosen, prev = [], None
    for a, b in zip(bounds[:-1], bounds[1:]):
        if cuts is not None and cuts[a]:
            prev = None
        if pick == "first" or b - a <= 1:
            i = a
        elif pick == "middle":
            i = (a + b - 1) // 2
        else:
            cand = a
            if prev is not None and prev == a - 1:
                best_rest = float(sharp[a + 1:b].max().item())
                if float(sharp[a].item()) <= 1.35 * best_rest:
                    cand = a + 1
            ideal = min(max(prev + (b - a), cand), b - 1) if prev is not None else cand
            best = cand + int(torch.argmax(sharp[cand:b]).item())
            i = best if float(sharp[best].item()) > 1.15 * float(sharp[ideal].item()) else ideal
        chosen.append(i)
        prev = i
    return chosen


def apply_cadence(frames, mode, pick, sensitivity=1.0):
    frames = frames.float()
    t = frames.shape[0]
    if t < 2 or mode == "ones":
        return frames
    cuts = _detect_cuts(frames) if t > 2 else [False] * t
    starts = _plan_holds(frames, mode, sensitivity=sensitivity, cuts=cuts)
    sharp = _sharpness(frames) if pick == "sharpest" else None
    chosen = _pick_holds(t, starts, pick, sharp, cuts)
    out = frames.clone()
    bounds = list(starts) + [t]
    for (a, b), i in zip(zip(bounds[:-1], bounds[1:]), chosen):
        out[a:b] = frames[i]
    log.info("H3-TED AnimeCadence: %d frames -> %d drawings "
             "(%s, pick=%s, %d cut(s)).", t, len(starts), mode, pick,
             sum(cuts))
    return out


# ---------------------------------------------------------------------------
# Context Windows: long clips sampled in overlapping temporal windows
# ---------------------------------------------------------------------------
def context_windows_patch(model, context_length=124, context_overlap=39,
                          fuse_method="pyramid", freenoise=True,
                          split_conds_to_windows=False,
                          sequential_steps=0, carry_frames=5):
    """Apply ComfyUI's MiniMax H3 context-window patch to a ModelPatcher clone.

    Port of ``comfy_extras.nodes_context_windows.MiniMaxH3ContextWindowsNode``
    (same core ``IndexListContextHandler`` configuration) so the internal
    render path can sample long clips without an external patch node between
    this node and its sampler.  Returns the patched clone; the input model is
    left untouched.
    """
    try:
        import comfy.context_windows as context_windows
    except Exception as exc:
        raise RuntimeError(
            "H3-TED: context_windows is enabled, but this ComfyUI "
            "build has no context-window support (comfy.context_windows is "
            "missing). Update ComfyUI or disable context_windows.") from exc
    needed = ("IndexListContextHandler", "ContextSchedules",
              "create_prepare_sampling_wrapper", "create_sampler_sample_wrapper",
              "get_matching_context_schedule", "get_matching_fuse_method")
    missing = [name for name in needed if not hasattr(context_windows, name)]
    if missing:
        raise RuntimeError(
            "H3-TED: installed ComfyUI is missing context-window "
            "support (%s). Update ComfyUI or disable context_windows."
            % ", ".join(missing))
    try:
        from comfy_extras.nodes_minimax_h3 import video_latent_t
    except Exception:  # same formula H3's latent token grid uses
        def video_latent_t(frame_count):
            frame_count = int(frame_count)
            return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2

    try:
        context_length = int(round(float(context_length)))
        context_overlap = int(round(float(context_overlap)))
        sequential_steps = max(0, int(round(float(sequential_steps))))
        carry_frames = int(round(float(carry_frames)))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "H3-TED: context_length, context_overlap, "
            "sequential_steps and carry_frames must be numbers.") from exc

    # The standalone node works in real frames on the 17k+5 grid and converts
    # to latent token counts here; the core handler itself is token-based.
    frames_len = max(22, context_length)
    frames_ovl = max(5, context_overlap)
    frames_carry = max(5, carry_frames)
    tokens_len = max(7, int(video_latent_t(frames_len)))
    tokens_ovl = max(0, min(int(video_latent_t(frames_ovl)), tokens_len - 5))
    tokens_carry = max(2, int(video_latent_t(frames_carry)))

    model = model.clone()
    model.model_options["context_handler"] = context_windows.IndexListContextHandler(
        context_schedule=context_windows.get_matching_context_schedule(
            context_windows.ContextSchedules.STATIC_STANDARD),
        fuse_method=context_windows.get_matching_fuse_method(str(fuse_method)),
        context_length=tokens_len,
        context_overlap=tokens_ovl,
        context_stride=1,
        closed_loop=False,
        dim=2,                       # temporal axis of the packed video latent
        freenoise=bool(freenoise),
        split_conds_to_windows=bool(split_conds_to_windows),
        causal_window_fix=False,     # H3 windows already start on chunk boundaries
        sequential_steps=sequential_steps,
        sequential_carry=tokens_carry,
    )
    # Estimate sampling/VRAM for a single window instead of the whole clip;
    # without this the long clip's packed noise shape still budgets one pass.
    context_windows.create_prepare_sampling_wrapper(model)
    # FreeNoise shuffles noise across windows; sequential mode samples windows
    # one at a time instead (and skips FreeNoise by design).
    if freenoise or sequential_steps > 0:
        context_windows.create_sampler_sample_wrapper(model)
    log.info("H3-TED ContextWindows: window %d frames/%d latents "
             "(overlap %d/%d), fuse=%s, freenoise=%s, split_conds=%s, "
             "sequential_steps=%d, carry=%d frames/%d latents.",
             frames_len, tokens_len, frames_ovl, tokens_ovl, fuse_method,
             bool(freenoise), bool(split_conds_to_windows), sequential_steps,
             frames_carry, tokens_carry)
    return model


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def render(model, sampler, sigmas, noise, positive, latent, vae, audio_vae,
           anime_cadence=False, cadence_mode="twos", cadence_pick="sharpest",
           cadence_sensitivity=1.0,
           relay_hires=False, hires_scale=1.5, hires_sigma=0.6, hires_steps=2,
           res_cascade=False, cascade_split=0.5, cascade_scale=1.5,
           fast_derope=False, derope_threshold=0.09, derope_sigma=0.45,
           derope_steps=4, derope_feather=3,
           context_windows=False, context_length=124, context_overlap=39,
           context_fuse_method="pyramid", context_freenoise=True,
           context_split_conds=False, context_sequential_steps=0,
           context_carry_frames=5,
           desmear_enabled=False, desmear_model="",
           desmear_motion_mode="auto adaptive 4x (1x/2x/3x/4x)",
           desmear_steps=2, desmear_sharpen=0.0,
           seamless_loop=False, loop_references="in step", loop_plays=1):
    """Sample, decode and apply the enabled adapted passes.

    Returns ``(frames, audio)``; ``audio`` is None without an audio VAE.
    With ``seamless_loop`` the model's time axis is closed into a ring and
    video/audio are decoded around the join (internal render only).
    """
    if sigmas is None or sigmas.numel() < 2:
        raise ValueError("H3-TED: sigmas must contain at least two "
                         "values to render internally.")

    if seamless_loop:
        try:
            _lp = int(loop_plays)
        except (TypeError, ValueError):
            _lp = 1
        loop_plays = max(1, min(16, _lp))
        if str(loop_references) not in ("in step", "free"):
            raise ValueError("H3-TED: loop_references must be 'in step' or 'free'.")
        ignored = []
        for _name, _val in (
                ("anime_cadence", anime_cadence),
                ("relay_hires", relay_hires),
                ("res_cascade", res_cascade),
                ("fast_derope", fast_derope),
                ("desmear_enabled", desmear_enabled),
                ("context_windows", context_windows)):
            if _val:
                ignored.append(_name)
        if ignored:
            log.warning("H3-TED: seamless_loop ignores unsupported finishing "
                        "pass(es): %s.", ", ".join(ignored))
        anime_cadence = relay_hires = res_cascade = fast_derope = \
            desmear_enabled = context_windows = False

    log.info("H3-TED: internal render -- %d steps, toggles: "
             "cascade=%s hires=%s derope=%s desmear=%s cadence=%s context_windows=%s%s.",
             int(sigmas.numel()) - 1, bool(res_cascade), bool(relay_hires),
             bool(fast_derope), bool(desmear_enabled), bool(anime_cadence),
             bool(context_windows),
             (", seamless_loop=%s/%s, plays=%d" % (True, loop_references, loop_plays))
             if seamless_loop else "")

    if context_windows:
        model = context_windows_patch(
            model, context_length=context_length, context_overlap=context_overlap,
            fuse_method=context_fuse_method, freenoise=context_freenoise,
            split_conds_to_windows=context_split_conds,
            sequential_steps=context_sequential_steps,
            carry_frames=context_carry_frames)

    h3_loop = None
    if seamless_loop:
        from . import h3_loop as _h3_loop
        h3_loop = _h3_loop
        model = h3_loop.loop_model(model, references=loop_references)
        log.info("H3-TED: seamless loop active -- circular time, references=%s, "
                 "plays=%d.", loop_references, loop_plays)

    # One overall progress bar: main sampling steps + optional repair passes
    # + video/audio decode. Each stage maps its own sampler callback into its
    # slice, so the editor bar tracks the whole render monotonically instead
    # of sitting at 0 until the node returns.
    main_units = max(1, int(sigmas.numel()) - 1)
    desmear_units = max(1, int(desmear_steps)) if desmear_enabled else 0
    hires_units = max(1, int(hires_steps)) if relay_hires else 0
    derope_units = max(1, int(derope_steps)) if fast_derope else 0
    audio_units = 1 if audio_vae is not None else 0
    prog = _RenderProgress(main_units + desmear_units + 1
                           + hires_units + derope_units + audio_units)
    cur = 0

    if res_cascade:
        final = cascade_render(model, positive, noise, sampler, sigmas, latent,
                               cascade_split, cascade_scale,
                               progress=prog, progress_base=cur,
                               progress_span=main_units)
    else:
        final = sample_once(model, positive, noise, sampler, sigmas, latent,
                            on_step=_stage_cb(prog, cur, main_units))
    cur += main_units
    prog.update(cur)

    frames = None
    if desmear_enabled:
        # Latent-space temporal repair runs on the Pass-1 latent BEFORE any
        # pixel-space detail/cleanup pass. It decodes its own repaired frames on
        # the hold map; `final` keeps the Pass-1 audio stream for downstream
        # RelayHires / FastDerope / audio decode. Calm 1x clips return None.
        try:
            from .h3_desmear import desmear_render
        except Exception as exc:
            raise RuntimeError(
                "H3-TED: de-smear needs this ComfyUI build's MiniMax H3 "
                "latent-upscaler support (comfy.ldm.minimax.latent_upscaler). "
                "Update ComfyUI or disable desmear_enabled.") from exc
        try:
            frames = desmear_render(
                model, positive, noise, sampler, sigmas, vae, final,
                desmear_model, desmear_motion_mode, desmear_steps, desmear_sharpen,
                on_step=_stage_cb(prog, cur, desmear_units),
            )
        except Exception as exc:
            log.error("H3-TED De-Smear failed: %s", exc)
            raise
        cur += desmear_units
        prog.update(cur)
    if frames is None:
        if seamless_loop:
            frames = h3_loop.decode_loop_frames(vae, final)
        else:
            frames = _decode_video(vae, final)
    cur += 1
    prog.update(cur)

    if relay_hires:
        detail, redrawn = relay_hires_render(
            model, positive, noise, sampler, sigmas, vae, final, frames,
            hires_scale, hires_sigma, hires_steps,
            on_step=_stage_cb(prog, cur, hires_units))
        if detail is not None:
            final, frames = detail, redrawn
        cur += hires_units
        prog.update(cur)

    if fast_derope:
        frames = derope_render(
            model, positive, noise, sampler, sigmas, vae, final, frames,
            derope_threshold, derope_sigma, derope_steps, derope_feather,
            on_step=_stage_cb(prog, cur, derope_units))
        cur += derope_units
        prog.update(cur)

    if anime_cadence:
        frames = apply_cadence(frames, cadence_mode, cadence_pick,
                               cadence_sensitivity)

    audio = None
    if audio_vae is not None:
        try:
            if seamless_loop:
                audio = h3_loop.decode_loop_audio(audio_vae, final, frames.shape[0])
            else:
                audio = _decode_audio(audio_vae, final)
        except Exception as exc:
            log.warning("H3-TED: audio decode failed (%s); returning "
                        "picture only.", exc)
            audio = None
        cur += audio_units
        prog.update(cur)
    if seamless_loop and loop_plays > 1:
        frames = frames.repeat(loop_plays, 1, 1, 1)
        if audio is not None and audio.get("waveform") is not None:
            audio = dict(audio)
            audio["waveform"] = audio["waveform"].repeat(1, 1, loop_plays)
    prog.finish()

    return frames, audio
