"""MiniMax H3 Image to Video, with per-keyframe strength and middle-frame waypoints.

A duplicate of the core MiniMaxH3ImageToVideo node (comfy_extras/nodes_minimax_h3.py)
with three additions:

- `first_frame_strength` / `last_frame_strength`, which weaken either keyframe so it
  acts as a target the motion drifts toward rather than a frame it must land on
- middle keyframes at arbitrary points in the clip, each with its own strength and
  optional description (see middle_frame_patch.py for how the anchor is placed)

How it works
------------
H3 feeds keyframes to the DiT as condition rows that ride through every sampling
step and are never denoised. The DiT's own strength knob (`visual_cond_noise_aug`,
default 0.999) blends every condition latent toward gaussian noise -- but it is a
single global value, so it cannot weaken one keyframe without equally weakening the
other. This node instead dilutes each keyframe's condition latent directly, before
it is attached to the conditioning, with an independent dial per frame.

The blend is LINEAR (the flow-matching forward process, same form as core's
global aug):

    z' = a*z + (1 - a) * noise,   a = s * VISUAL_COND_TIMESTEP,   for s <= 1

and — via h3_row_aug_patch — each row's modulation timestep is relabeled to `a`,
exactly as core does for its global knob. The model then reads a softened
keyframe as "a reference at noise level a" (in-distribution) rather than "a
clean image full of static" (the old variance-preserving blend without
relabeling, which caused visible distortion at sub-1.0 strengths). When the
label patch cannot install (core drift, turbo LoRA), we fall back to the
linear blend with the global label -- degraded but sane. We could not relabel per keyframe
(both keyframes share the "cond" segment kind), so the model still reads this row
as near-clean. Keeping unit variance means it reads as a properly-exposed noisy
frame instead of a washed-out one, which avoids low-contrast endings.
"""

import logging
import math
import os

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.nested_tensor
import folder_paths
import nodes
import node_helpers
from comfy_api.latest import ComfyExtension, io, InputImpl

import comfy.model_management

from . import (extra_conds_patch, h3_audio, h3_core, h3_freeze, h3_latent_cache,
               h3_motion_ext, h3_prompt_spec, h3_row_aug_patch, h3_time_warp,
               middle_frame_patch, turbo_compat)

try:
    from comfy.ldm.minimax.model import VISUAL_COND_TIMESTEP as _VIS_T
except Exception:  # core moved the constant; 0.999 is its long-standing value
    _VIS_T = 0.999

try:
    from comfy.ldm.minimax.model import AUDIO_COND_TIMESTEP as _AUD_T
except Exception:
    _AUD_T = 1.0


# --- De-Smear temporal upscaler model selector ------------------------------
# Checkpoints live in ComfyUI/models/h3_temporal_models/*.safetensors. The
# options are read when the node schema is built, so dropping a newer drop-in
# version (V3, V2, V1, ...) into that folder (then restarting ComfyUI) makes
# it selectable without code changes.
DESMEAR_MOTION_MODES = [
    "auto adaptive 4x (1x/2x/3x/4x)",
    "auto adaptive 3x (1x/2x/3x)",
    "auto 2x", "auto 3x", "auto 4x",
    "full 2x", "full 3x", "full 4x",
]


def _desmear_models():
    base = os.path.join(folder_paths.models_dir, "h3_temporal_models")
    if not os.path.isdir(base):
        return []
    out = []
    try:
        for root, _dirs, files in os.walk(base):
            for fn in files:
                if fn.lower().endswith(".safetensors"):
                    rel = os.path.relpath(os.path.join(root, fn), base)
                    out.append(rel.replace(os.sep, "/"))
    except OSError:
        return []
    return sorted(set(out))


def _pick_default_desmear_model(models):
    if not models:
        return "none"
    for preferred in (
        "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors",
        "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors",
        "minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors",
    ):
        if preferred in models:
            return preferred
    desmear = sorted((m for m in models if "desmear" in m.lower()), reverse=True)
    if desmear:
        return desmear[0]
    if "h3_temporal_v2_bf16.safetensors" in models:
        return "h3_temporal_v2_bf16.safetensors"
    return models[0]


def crop_box(src_w, src_h, out_w, out_h, zoom, center_x, center_y):
    """Pixel box of aspect out_w:out_h, shrunk by `zoom`, centred and kept in bounds.

    Returns (x0, y0, x1, y1) and the zoom at which the box stops covering the output
    resolution (i.e. where real upscaling would begin).
    """
    aspect = out_w / out_h
    # largest window of the target aspect that fits inside the source
    if src_w / src_h > aspect:
        base_w, base_h = src_h * aspect, float(src_h)
    else:
        base_w, base_h = float(src_w), src_w / aspect

    lossless_zoom = min(base_w / out_w, base_h / out_h)

    crop_w = base_w / zoom
    crop_h = base_h / zoom
    # floor jointly so extreme zoom on tiny sources can't break the aspect lock
    k = max(1.0 / crop_w, 1.0 / crop_h, 1.0)
    crop_w *= k
    crop_h *= k
    cx = min(max(center_x * src_w, crop_w / 2.0), src_w - crop_w / 2.0)
    cy = min(max(center_y * src_h, crop_h / 2.0), src_h - crop_h / 2.0)

    x0 = int(round(cx - crop_w / 2.0))
    y0 = int(round(cy - crop_h / 2.0))
    x1 = min(src_w, x0 + max(1, int(round(crop_w))))
    y1 = min(src_h, y0 + max(1, int(round(crop_h))))
    x0 = max(0, min(x0, x1 - 1))
    y0 = max(0, min(y0, y1 - 1))
    return (x0, y0, x1, y1), lossless_zoom

FPS_HINT = 24  # for the "at N.N seconds" prompt labels only

try:
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _resize, adapt_canvas
except ImportError:  # core moved or renamed the helpers -- keep working standalone
    import comfy.model_management
    import comfy.nested_tensor
    import comfy.utils

    FPS = 24
    AUDIO_LATENT_FPS = 40

    def _align_frame_count(n):
        while n % 17 != 5:
            n += 1
        return n

    def _video_latent_t(frame_count):
        return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2

    def _resize(image, width, height, crop):
        samples = image[..., :3].movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
        return samples.movedim(1, -1)

    def _empty_av_latent(width, height, length, batch_size=1):
        frame_count = _align_frame_count(max(5, length))
        latent_t = _video_latent_t(frame_count)
        audio_t = round((frame_count / FPS) * AUDIO_LATENT_FPS)
        device = comfy.model_management.intermediate_device()
        video = torch.zeros([batch_size, 24, latent_t, height // 16, width // 16], device=device)
        audio = torch.zeros([batch_size, 32, 2, audio_t], device=device)
        return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}, frame_count

    def adapt_canvas(width, height):
        # 768-short-edge canvas with 768*1344 area cap, per-axis round to 32
        ratio = width / height
        if ratio >= 1.0:
            nom_w, nom_h = 768 * ratio, 768.0
        else:
            nom_w, nom_h = 768.0, 768 / ratio
        if nom_w * nom_h > 768 * 1344:
            s = math.sqrt((768 * 1344) / (nom_w * nom_h))
            nom_w, nom_h = nom_w * s, nom_h * s
        return (max(32, round(nom_w / 32) * 32), max(32, round(nom_h / 32) * 32))


# Deterministic, mirroring the core's habit of restarting the same RNG stream for
# every condition latent, so a given strength always yields the same guide.
#
# Unlike core we vary the stream *per role*: core reuses one stream for every
# condition, which is harmless when only one latent is diluted, but if both
# keyframes are weakened they would receive the identical noise field at both ends
# of the clip -- a static texture the model can lock onto. The seeds are pinned to
# the role, not to list position, so a frame's noise never changes based on whether
# the other frame happens to be connected.
LAST_FRAME_NOISE_SEED = 0
FIRST_FRAME_NOISE_SEED = 1
MIDDLE_FRAME_NOISE_SEED_BASE = 100  # middle N gets 100 + N, well clear of the two above

# Used when middle frames are connected but the spec is left empty: waypoints spread
# evenly through the clip at a deliberately loose strength.
AUTO_MIDDLE_STRENGTH = 1.0  # MUST match web/h3_timeline.js

# Reference images default to a full-strength identity lock; the spec overrides.
AUTO_REF_STRENGTH = 1.0
REF_NOISE_SEED_BASE = 200
REF_AUDIO_NOISE_SEED_BASE = 300
REF_VIDEO_NOISE_SEED_BASE = 400
REF_VIDEO_AUDIO_NOISE_SEED_BASE = 500
V2V_NOISE_SEED = 600      # v2v structure scramble (video then audio stream)
REF_VIDEO_MAX_SECONDS = 15  # core's stated trained range for reference videos
REF_VIDEO_FPS_MODES = [
    "nearest 24 fps (drop/duplicate)",
    "blend to 24 fps",
]
REF_VIDEO_SCALE_MIN = 0.25
REF_VIDEO_SCALE_MAX = 2.0
CANVAS_MULTIPLE = 32
REF_IMAGE_SHORT_EDGE = 2048

# Motion context: the previous clip's tail pinned at the new clip's head, so
# instantaneous motion (velocity, direction) and the actual audio waveform
# continue through a join instead of being re-decided / imitated. Technique
# absorbed from ComfyUI-H3-Motion-Context (see README credit); Peter
# render-verified their approach before we adopted it natively.
MC_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)  # pixel frames covered by latent step k%5
MC_VIDEO_RUN_GRID = (39, 22, 5, 1)    # run lengths the video VAE distinguishes
MC_AUDIO_END_KEY = extra_conds_patch.MC_AUDIO_END_KEY   # older layout only
MC_ANCHOR_CLAMP = 0.08    # max brightness nudge per link (0-1 RGB scale)
MC_NOISE_SEED_BASE = 700  # per-block seeds for sub-1.0 context strength
MC_AUDIO_SEED = 760       # for sub-1.0 context strength on the pinned sound
SOUND_ANCHOR_SEED_BASE = 770   # per-anchor seeds for sub-1.0 anchored sound

# WHY THERE IS NO SAFE TAIL BRIDGE HERE.
#
# The first frame after a pinned head is unstable: the first free latent step is
# decoded with the pinned step as its temporal context, so it arrives at the
# CONTEXT's exposure rather than the one the model settles on. Two obvious fixes
# both cost more than the problem:
#
#   drop it            -- loses 1/24 s at every link.
#   bridge it          -- stop pinning a couple of frames before the previous
#                         clip stops playing, and let its real frames cover
#                         those instants (Herrgotts-H3-Infinite-Continuation-
#                         Suite's Safe Tail Bridge).
#
# The bridge was tried and reverted, because a pinned run has to end on a latent
# step boundary and a step is up to FOUR frames: holding back "two" frames really
# holds back a whole step. The model then never sees what happened in them, so it
# continues from its OWN invention of that moment while the reel shows the
# previous clip's real version -- measured on a chain where a car enters the
# frame during those four frames and then vanishes at the cut. A missing object
# is worse than a one-frame level blip.
#
# So: pin everything the previous clip delivers, lose no time, and correct the
# one unstable frame's LEVEL at export instead (h3_reel._luma_match, a decaying
# gain over the opening frames). Nothing is dropped, nothing diverges.
MC_BRIDGE_FRAMES = 0
MC_FRAME_RESCALE = 5.0 / 3.0   # audio latent steps per pixel frame


def mc_audio_anchor(end_frame, rt):
    """Where to put a pinned audio window that must END at `end_frame`.

    Returns (anchor_frame, end_frame_snapped, nudge_ms).

    The window reaches BACKWARDS from the join: `rt` audio steps ending at the
    instant the pinned picture ends. Expressed as a keyframe anchor that is a
    fraction of a frame -- and often slightly negative, since the sound reaches
    further back than the pinned frames do. Nothing minds: the anchor is only
    ever multiplied by FRAME_RESCALE.

    THE GRID. Audio rows sit one latent step apart, and every audio row the
    model has ever seen sat a whole number of steps from its origin. A pixel
    frame is 5/3 of a step, so a join at frame 22 lands at 36.667 -- two thirds
    of the way between two rows, where no pinned row ever coincides with a row
    the model is filling. That is a third of a step of phase error, 8.3 ms at
    40 Hz, which is the size of the late-join offset chains have been measured
    to have. So the end is snapped to the nearest whole step and the window
    placed from there; the pinned sound moves by at most half a step (12.5 ms)
    and every row lands exactly on the grid.

    Joins at a frame count divisible by 3 are already on the grid and are not
    moved at all -- a 39-frame context is exact, 22 and 5 are not.
    """
    end_t = MC_FRAME_RESCALE * float(end_frame)
    snapped = float(round(end_t))
    nudge_ms = (snapped - end_t) / 40.0 * 1000.0
    return (snapped - float(rt)) / MC_FRAME_RESCALE, snapped / MC_FRAME_RESCALE, nudge_ms


def mc_audio_block(z_a, rt, mc_span):
    """The pinned sound, in whichever form this ComfyUI can carry it.

    Returns (keyframe, ref_block, note) with exactly one of the first two set.

    Current core lets a keyframe carry `audio_latent`, which gives it a
    cond_audio segment anchored at the keyframe's own coordinate -- exactly what
    a window reaching back from the join needs, with nothing patched. The older
    layout reads only a keyframe's picture, so there the sound has to ride the
    reference machinery and have its coordinates moved afterwards
    (extra_conds_patch.relocate_context_audio).

    Both land on the same coordinates. The keyframe form is preferred because it
    keeps the pinned sound out of the reference list entirely, so it stops
    competing with real reference audio for ordinals.
    """
    anchor, end_frame, nudge = mc_audio_anchor(mc_span, rt)
    if h3_core.keyframe_audio():
        return ({"resolved_frame_index": anchor, "audio_latent": z_a,
                 extra_conds_patch.AUDIO_END_KEY: end_frame,
                 "audio_steps": int(rt)}, None, nudge)
    return (None, {"kind": "audio", "ref_audio_t": int(rt), "audio_latent": z_a,
                   MC_AUDIO_END_KEY: end_frame}, nudge)


def mc_step_offsets(latent_t):
    """Pixel-frame index at which each latent step of a video run begins.

    The exclusive cumulative sum of MC_FRAME_PER_TOKEN: [0, 1, 5, 9, 13, 17, 18, ...].
    Each step becomes one keyframe anchored at exactly this offset, so the pinned
    content and its RoPE time coordinate agree.
    """
    out, acc = [], 0
    for k in range(latent_t):
        out.append(acc)
        acc += MC_FRAME_PER_TOKEN[k % 5]
    return out


def mc_pixel_frames(latent_t):
    """Pixel frames covered by latent_t latent steps of a video run."""
    return sum(MC_FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def mc_slice_from_latent(entry, run, cut_frame):
    """Take a run's worth of steps out of a cached clip's TAIL latent.

    The alternative to re-encoding: the previous clip's own latent is the
    model's output, so slicing it skips decode -> encode entirely.

    A clip's latent always has T = 2 (mod 5) steps (the 17k+5 frame grid), so
    the LAST 2/7/12 steps always begin at temporal phase 0 and cover exactly
    5/22/39 frames -- identical in layout to freshly encoding that tail. A cut
    mid-clip can start at any phase, so offsets come from each step's real
    phase rather than being assumed.

    Only the tail is cached (see h3_latent_cache.KEEP_VIDEO_STEPS), so indices
    are computed against the WHOLE clip and then mapped into the buffer;
    anything reaching further back than the buffer returns None and the caller
    re-encodes.

    Returns (blocks, offsets, span, head_start, head_end) or None, where
    head_start/head_end are the SOURCE pixel frames the pinned run covers --
    the caller needs them to place the join, since the run no longer necessarily
    ends where it was asked to (phase alignment and the safe-tail bridge both
    move it).
    """
    lat = entry["video"]
    T = int(entry.get("t_total") or lat.shape[2])
    kept = int(entry.get("kept") or lat.shape[2])
    base = T - kept                    # global index of the buffer's first step
    n_steps = next((n for n in range(1, T + 1) if mc_pixel_frames(n) == run), None)
    if n_steps is None or n_steps > T:
        return None
    starts, ends, acc = [], [], 0
    for k in range(T):
        starts.append(acc)
        acc += MC_FRAME_PER_TOKEN[k % 5]
        ends.append(acc - 1)           # last pixel frame this step covers
    # END AT OR BEFORE THE CUT. Taking the step that CONTAINS the cut overshoots
    # it by up to 3 frames -- which quietly pins footage from after the handover,
    # and with a freeze-trimmed cut that is exactly the frozen material the trim
    # existed to avoid.
    j = max((k for k in range(T) if ends[k] <= int(cut_frame) - 1), default=None)
    if j is None:
        return None
    # START ON PHASE 0. A latent step's content is a window of pixel frames whose
    # width depends on its phase, so a run starting at phase 3 tiles time as
    # (4,4,1,4,4,...) while the target the model is filling tiles it as
    # (1,4,4,4,4,...). Pinning one against the other hands the model latents whose
    # windows are offset from the ones it would produce at those coordinates.
    # Extending the run back to a phase-0 boundary makes the two tilings identical.
    # It pins more frames than asked for; those come off the delivered head, which
    # is a repeat of the source anyway, and the alternative -- moving the handover
    # earlier instead -- would spend real footage from the previous clip.
    # (phase_aligned_extended in Herrgotts-H3-Infinite-Continuation-Suite.)
    # Of the two phase-0 boundaries either side of the ideal start, take whichever
    # gives a run closest to the length asked for. Always rounding DOWN can cost a
    # lot: at a handover two frames inside the clip the ideal start sits just past
    # a boundary, and flooring reaches five steps further back -- 35 pinned frames
    # where 22 were wanted, every one of them repeated footage at the head of the
    # delivered clip. Rounding to the nearer boundary keeps it at 18.
    ideal = j - n_steps + 1
    cands = [c for c in (((ideal // 5) * 5), ((ideal // 5) * 5 + 5))
             if 0 <= c <= j - 1]
    if not cands:
        return None
    i0 = min(cands, key=lambda c: abs((ends[j] - starts[c] + 1) - run))
    if i0 < base or j >= T:
        return None                    # outside the cached tail
    blocks = [lat[:, :, k - base:k - base + 1] for k in range(i0, j + 1)]
    offs = [starts[k] - starts[i0] for k in range(i0, j + 1)]
    return blocks, offs, ends[j] - starts[i0] + 1, starts[i0], ends[j]


def parse_ref_spec(spec, count, field="ref_spec"):
    """Parse a strength spec: one 'strength' per reference, or empty for 1.0."""
    lines = [ln.strip() for ln in spec.splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    if count and not lines:
        return [AUTO_REF_STRENGTH] * count
    if len(lines) != count:
        raise ValueError(
            "H3-TED: %s has %d line(s) but %d reference(s) are "
            "connected. One strength per reference, or leave it empty for %.1f."
            % (field, len(lines), count, AUTO_REF_STRENGTH))
    out = []
    for i, line in enumerate(lines):
        try:
            s = float(line.split(",")[0].strip())
        except ValueError:
            raise ValueError("H3-TED: %s line %d (%r) must be a number."
                             % (field, i + 1, line))
        if not 0.0 <= s <= 2.0:
            raise ValueError("H3-TED: %s strength on line %d must be 0.0-2.0, "
                             "got %s" % (field, i + 1, s))
        out.append(s)
    return out


def parse_video_ranges(text, count, field="ref_video_ranges"):
    """Parse per-video trim ranges, paired with the sockets-then-files order.

    One line per reference video: ``start, end`` in seconds, a single ``start``
    (to the clip end), or ``-`` / blank for the whole clip.  ``end = 0`` also
    means the clip end.  Missing lines pad with whole-clip entries; extra lines
    are ignored with a warning (mirrors parse_crop_spec).
    """
    lines = file_lines(text)
    if len(lines) > count:
        logging.warning("H3-TED: %s has %d range line(s) for %d video(s) -- "
                        "extra lines ignored; use '-' to skip a video.", field, len(lines), count)
    lines = lines[:count]
    while len(lines) < count:
        lines.append("-")
    out = []
    for i, line in enumerate(lines):
        raw = line.strip()
        if raw in ("", "-", "none"):
            out.append(None)
            continue
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) not in (1, 2):
            raise ValueError(
                "H3-TED: %s line %d (%r) must be 'start, end', 'start', "
                "or '-' (seconds)." % (field, i + 1, line))
        try:
            start = float(parts[0])
            end = float(parts[1]) if len(parts) == 2 and parts[1] != "" else 0.0
        except ValueError:
            raise ValueError("H3-TED: %s line %d (%r) must contain numbers."
                             % (field, i + 1, line))
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("H3-TED: %s line %d (%r) must be finite."
                             % (field, i + 1, line))
        if start < 0.0 or end < 0.0:
            raise ValueError("H3-TED: %s line %d (%r) cannot be negative."
                             % (field, i + 1, line))
        if end > 0.0 and end <= start:
            raise ValueError("H3-TED: %s line %d (%r) ends at/before its start."
                             % (field, i + 1, line))
        out.append({"start": start, "end": end})
    return out


def parse_video_scales(text, count, field="ref_video_scales"):
    """Per-reference-video output-size policy, sockets-then-files order.

    One line per video:
      '-' / 'default'  -> core 768px-short-edge rule + ref_video_megapixels cap
      'auto' / 'target' / 'match target' -> match the generation canvas AREA
                            (preserving the video's own aspect, clamped 0.25x-2x)
      '0.25' .. '2.0'  -> linear multiplier of the default reference canvas
    Missing lines pad with default; extra lines are ignored with a warning.
    """
    lines = file_lines(text)
    if len(lines) > count:
        logging.warning("H3-TED: %s has %d line(s) for %d video(s) -- "
                        "extra lines ignored; use '-' for default sizing.", field, len(lines), count)
    lines = lines[:count]
    while len(lines) < count:
        lines.append("-")
    out = []
    for i, line in enumerate(lines):
        raw = line.strip()
        low = raw.lower()
        if low in ("", "-", "none", "default"):
            out.append(None)
            continue
        if low in ("auto", "target", "match target", "target canvas", "match"):
            out.append({"mode": "target"})
            continue
        try:
            s = float(low[:-1] if low.endswith("x") else low)
        except ValueError:
            raise ValueError(
                "H3-TED: %s line %d (%r) must be '-', 'auto'/'target', "
                "or a multiplier %s-%s." % (field, i + 1, line,
                                            REF_VIDEO_SCALE_MIN, REF_VIDEO_SCALE_MAX))
        if not math.isfinite(s) or s < REF_VIDEO_SCALE_MIN or s > REF_VIDEO_SCALE_MAX:
            raise ValueError(
                "H3-TED: %s line %d (%r) multiplier must be %s-%s."
                % (field, i + 1, line, REF_VIDEO_SCALE_MIN, REF_VIDEO_SCALE_MAX))
        out.append({"mode": "scale", "scale": s})
    return out


def ref_video_canvas(vw, vh, megapixels=0.0, spec=None, target_size=None):
    """Resolve the reference-video canvas (32px grid) for encode_ref_video.

    Returns (cw, ch, factor).  Base rule: ref_video_megapixels area cap when
    > 0, else core adapt_canvas (768 short edge / trained-area cap).  Then the
    per-video spec scales linearly, or 'target' matches the actual generation
    canvas AREA while preserving the video's aspect.  Linear factor is clamped
    to 0.25x-2.0x for both modes.
    """
    vw, vh = max(1, int(vw)), max(1, int(vh))
    if megapixels > 0.0:
        scale = min(1.0, math.sqrt((float(megapixels) * 1_000_000.0) / (vw * vh)))
        cw = max(CANVAS_MULTIPLE, round(vw * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        ch = max(CANVAS_MULTIPLE, round(vh * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    else:
        cw, ch = adapt_canvas(vw, vh)
        if vw * vh < cw * ch:  # never upscale a small source
            cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    cw, ch = int(cw), int(ch)
    factor = 1.0
    if isinstance(spec, dict):
        if spec.get("mode") == "target":
            tw, th = target_size if target_size else (0, 0)
            tw, th = float(tw or 0), float(th or 0)
            if tw > 0 and th > 0 and cw > 0 and ch > 0:
                factor = math.sqrt((tw * th) / float(cw * ch))
        elif spec.get("mode") == "scale":
            factor = float(spec.get("scale", 1.0))
    factor = max(REF_VIDEO_SCALE_MIN, min(REF_VIDEO_SCALE_MAX, factor))
    if abs(factor - 1.0) > 1e-9:
        cw = max(CANVAS_MULTIPLE, int(round(cw * factor / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)
        ch = max(CANVAS_MULTIPLE, int(round(ch * factor / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)
    cw = max(CANVAS_MULTIPLE, min(16384, cw))
    ch = max(CANVAS_MULTIPLE, min(16384, ch))
    return cw, ch, factor


def trim_video_seconds(frames, soundtrack, start, end, fps=FPS_HINT, field="reference video"):
    """Slice decoded 24 fps frames + soundtrack to [start, end) seconds.

    Returns (frames, soundtrack).  At least 5 frames must remain (H3's minimum
    reference video run is 5 frames on its 17k+5 grid after encode trimming).
    """
    n = int(frames.shape[0])
    s = max(0, int(round(float(start) * fps)))
    e = n if float(end) <= 0.0 else min(n, int(round(float(end) * fps)))
    if s >= n:
        raise ValueError("H3-TED: %s trim starts at %.2fs, past the %.2fs "
                         "clip." % (field, start, n / float(fps)))
    if e <= s:
        raise ValueError("H3-TED: %s trim %.2fs..%.2fs leaves no frames."
                         % (field, start, start if end <= 0 else end))
    if e - s < 5:
        raise ValueError("H3-TED: %s trim %.2fs..%.2fs leaves %d frame(s); "
                         "need at least 5 frames." % (field, start, start, e - s))
    f2 = frames[s:e]
    snd2 = soundtrack
    if soundtrack is not None and soundtrack.get("waveform") is not None:
        sr = int(soundtrack["sample_rate"])
        a0 = int(round(s / float(fps) * sr))
        a1 = int(round(e / float(fps) * sr))
        snd2 = {"waveform": soundtrack["waveform"][..., a0:a1], "sample_rate": sr}
    return f2, snd2


def cap_video_seconds(frames, soundtrack, max_seconds, fps=FPS_HINT, label="reference video"):
    """Cap decoded frames + soundtrack to max_seconds (H3 reference trained range)."""
    maxf = int(round(max_seconds * fps))
    n = int(frames.shape[0])
    if n <= maxf:
        return frames, soundtrack
    logging.info("H3-TED: %s is %.1fs -- keeping the first %ds (trained "
                 "reference range).", label, n / float(fps), max_seconds)
    f2 = frames[:maxf]
    snd2 = soundtrack
    if soundtrack is not None and soundtrack.get("waveform") is not None:
        sr = int(soundtrack["sample_rate"])
        snd2 = {"waveform": soundtrack["waveform"][..., :int(round(max_seconds * sr))],
                "sample_rate": sr}
    return f2, snd2


def encode_ref_image(vae, img, width, height, ref_image_size, megapixels=0.0):
    """Mirror the core reference node's image sizing, then VAE-encode.

    'match' scales the reference (down only, keeping aspect) to the generation's pixel
    area; 'max' uses the reference pipeline's 2048px short edge for best identity
    fidelity. Reference rows ride through every sampling step, so 'max' is costly.
    A megapixels value > 0 overrides both with an explicit area cap (down only) --
    keyframes never need this (they are cover-cropped to the canvas regardless), so
    it applies to references alone.
    """
    h, w = img.shape[1], img.shape[2]
    if megapixels > 0.0:
        scale = min(1.0, math.sqrt((megapixels * 1_000_000.0) / (w * h)))
    elif ref_image_size == "match":
        scale = min(1.0, math.sqrt((width * height) / (w * h)))
    else:
        scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
    tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    resized = _resize(img[:1], tw, th, "disabled")
    return resized, {"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                     "latent": vae.encode(resized)}


def file_lines(text):
    return [ln.strip() for ln in (text or "").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def parse_crop_spec(text, count, field="crops"):
    """Crop lines -> [(cx, cy, zoom) | None] * count, padded/truncated to count.

    One line per image in the combined (sockets-then-files) ordering; '-' means no
    crop. Written by the editor's framing tool, hand-editable like the other specs.
    """
    all_lines = file_lines(text)
    if len(all_lines) > count:
        logging.warning("H3-TED: %s has %d framing line(s) for %d item(s) -- extra "
                        "lines ignored; check for a stale framing after removing something.",
                        field, len(all_lines), count)
    out = []
    for i, line in enumerate(all_lines[:count]):
        if line in ("-", "none"):
            out.append(None)
            continue
        p = [x.strip() for x in line.split(",")]
        if len(p) != 3:
            raise ValueError("H3-TED: %s line %d (%r) must be "
                             "'center_x, center_y, zoom' or '-'." % (field, i + 1, line))
        try:
            cx, cy, z = float(p[0]), float(p[1]), float(p[2])
        except ValueError:
            raise ValueError("H3-TED: %s line %d (%r) -- values must be numbers."
                             % (field, i + 1, line))
        out.append((min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0), max(1.0, z)))
    while len(out) < count:
        out.append(None)
    return out


def apply_crop(img, crop, out_w=None, out_h=None):
    """Crop [B,H,W,C] pixels to a window chosen by (cx, cy, zoom).

    With out_w/out_h given, the window is locked to that aspect (keyframes: the
    generation canvas), so the downstream resize is distortion-free by
    construction. Without them the window keeps the source aspect (references:
    pure zoom/pan into the picture). Same crop_box maths as the Zoom & Pan loader.
    """
    if crop is None:
        return img
    h, w = img.shape[1], img.shape[2]
    if out_w is None:
        out_w, out_h = w, h
    (x0, y0, x1, y1), _ = crop_box(w, h, out_w, out_h, crop[2], crop[0], crop[1])
    return img[:, y0:y1, x0:x1, :]


def load_input_audio(name, field):
    """Load an audio file from the input folder as {waveform [1,C,L], sample_rate}.

    Decodes through comfy's own audio loader (PyAV) when available, so wav / mp3 /
    m4a / flac all work — the same formats LoadAudio accepts. The editor's mic
    recorder uploads 16-bit WAV, which needs no special handling anywhere.
    """
    if not folder_paths.exists_annotated_filepath(name):
        raise ValueError("H3-TED: %s names %r, which is not in the input folder."
                         % (field, name))
    path = folder_paths.get_annotated_filepath(name)
    try:
        from comfy_extras.nodes_audio import load as _load_audio
    except Exception as exc:
        raise RuntimeError(
            "H3-TED: loading audio files needs ComfyUI's built-in audio loader "
            "(comfy_extras.nodes_audio / PyAV). Update ComfyUI.") from exc
    waveform, sr = _load_audio(path)          # [C, L]
    return {"waveform": waveform.unsqueeze(0), "sample_rate": sr}


def load_input_image(name, field):
    """Load an image from the ComfyUI input folder as [1, H, W, 3] float32.

    The *_file inputs let the node source images itself (the timeline UI's picker
    writes them), so unconnected slots don't need external Load Image nodes. A
    connected socket always wins over its file field.
    """
    if not folder_paths.exists_annotated_filepath(name):
        raise ValueError("H3-TED: %s names %r, which is not in the input folder."
                         % (field, name))
    img = node_helpers.pillow(Image.open, folder_paths.get_annotated_filepath(name))
    img = node_helpers.pillow(ImageOps.exif_transpose, img).convert("RGB")
    return torch.from_numpy(np.array(img).astype(np.float32) / 255.0)[None]


def mask_to_latent_grid(mask, lh, lw):
    """MASK [B,H,W] (1 = keep) -> [1,1,1,lh,lw], area-downsampled to the latent grid.

    'area' rather than a filtered resize: averaging over each latent cell is what a
    coverage fraction means, and it avoids ringing pushing values outside 0..1.
    """
    m = mask if mask.ndim == 3 else mask[None]
    m = m[:1].unsqueeze(1).to(torch.float32)                     # [1,1,H,W]
    m = torch.nn.functional.interpolate(m, size=(lh, lw), mode="area")
    return m.clamp(0.0, 1.0).unsqueeze(2)                        # [1,1,1,lh,lw]


def mask_to_pixel_grid(mask, h, w):
    """MASK [B,H,W] -> [1,h,w,1] for compositing against an image."""
    m = mask if mask.ndim == 3 else mask[None]
    m = m[:1].unsqueeze(1).to(torch.float32)
    m = torch.nn.functional.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    return m.clamp(0.0, 1.0).movedim(1, -1)                      # [1,h,w,1]


def weaken_cond_latent_masked(z, strength_map, seed):
    """Spatially-varying version of weaken_cond_latent.

    strength_map broadcasts against z. The single expression covers both regimes the
    scalar function splits on: where s <= 1 it is the variance-preserving blend
    s*z + sqrt(1-s^2)*noise, and where s > 1 the noise term falls to zero, leaving the
    plain amplification s*z. With a uniform map it reproduces the scalar path exactly,
    same RNG stream included.
    """
    z = z.to(torch.float32)
    s = strength_map.to(z.device, torch.float32)
    gen = torch.Generator("cpu").manual_seed(int(seed))
    noise = torch.randn(z.shape, generator=gen, dtype=torch.float32).to(z.device)
    keep = s.clamp(max=1.0)
    return s * z + (1.0 - keep) * noise


def load_input_video(name, field, max_seconds=REF_VIDEO_MAX_SECONDS,
                     fps_mode=REF_VIDEO_FPS_MODES[0]):
    """Load a video file from the input/output folder -> (frames [T,H,W,C], audio|None).

    Decodes via comfy's VideoFromFile (PyAV: mp4/webm/mov/mkv all work) and
    resamples to H3's 24 fps while preserving clip LENGTH.  Nearest mode
    ``nearest 24 fps (drop/duplicate)`` picks the nearest source frame for each
    24fps slot (frame-skip above 24fps, duplicate below).  ``blend to 24 fps``
    temporally blends the two neighbouring source frames instead (smoother
    motion, slight motion blur).  ``fps_mode`` only applies to file videos
    (v2v / motion context use the default).  max_seconds caps the result (the
    trained 15 s for reference videos); None keeps the whole file -- the v2v
    path needs that, because its section is cut in SOURCE time and may sit past
    15 s. (Decode is whole-file either way; the cap only trims what we keep.)
    """
    if not folder_paths.exists_annotated_filepath(name):
        raise ValueError("H3-TED: %s names %r, which is not in the input/output "
                         "folder." % (field, name))
    comp = InputImpl.VideoFromFile(folder_paths.get_annotated_filepath(name)).get_components()
    frames = comp.images
    if frames is None or frames.shape[0] == 0:
        raise ValueError("H3-TED: %r has no video frames." % name)
    fps = float(comp.frame_rate) if comp.frame_rate else float(FPS_HINT)
    duration = frames.shape[0] / max(fps, 1e-6)
    n_out = int(duration * FPS_HINT)
    if max_seconds is not None and n_out > max_seconds * FPS_HINT:
        n_out = max_seconds * FPS_HINT
        logging.info("H3-TED: %s %r is %.1fs -- keeping the first %ds "
                     "(trained reference range).", field, name, duration, max_seconds)
    if n_out < 5:
        raise ValueError("H3-TED: %r is under ~0.2s - reference videos need at "
                         "least 5 frames at 24 fps." % name)
    if fps_mode not in REF_VIDEO_FPS_MODES:
        raise ValueError("H3-TED: unknown ref_video_fps_mode %r (use %s)."
                         % (fps_mode, " or ".join(repr(m) for m in REF_VIDEO_FPS_MODES)))
    if fps_mode == "blend to 24 fps":
        max_i = int(frames.shape[0]) - 1
        sampled = []
        for i in range(n_out):
            pos = i * fps / float(FPS_HINT)
            i0 = int(math.floor(pos))
            if i0 >= max_i:
                sampled.append(frames[max_i])
                continue
            w = pos - i0
            if w <= 1e-6:
                sampled.append(frames[i0])
            else:
                i1 = min(max_i, i0 + 1)
                sampled.append(torch.lerp(frames[i0].to(torch.float32),
                                          frames[i1].to(torch.float32), float(w)))
        frames = torch.stack(sampled, dim=0)
        logging.info("H3-TED: %s %r: %.2f fps -> 24 fps (temporal blend), "
                     "%d frames kept.", field, name, fps, int(frames.shape[0]))
    else:
        idx = [min(frames.shape[0] - 1, int(round(i * fps / FPS_HINT))) for i in range(n_out)]
        frames = frames[idx]
        if abs(fps - FPS_HINT) > 0.01:
            logging.info("H3-TED: %s %r: %.2f fps -> 24 fps (nearest frame "
                         "drop/duplicate), %d frames kept.", field, name, fps, int(frames.shape[0]))
    audio = None
    if comp.audio is not None and comp.audio.get("waveform") is not None:
        wf = comp.audio["waveform"]
        if wf.ndim == 2:
            wf = wf.unsqueeze(0)
        sr = comp.audio["sample_rate"]
        keep = None if max_seconds is None else max_seconds * sr
        audio = {"waveform": wf[..., :keep] if keep else wf, "sample_rate": sr}
    return frames, audio


def encode_ref_video(vae, audio_vae, frames, soundtrack, frame_count, megapixels=0.0,
                     label="", spec=None, target_size=None):
    """Port of the core reference node's video path, plus an optional MP cap
    and per-video size policy (``spec`` from parse_video_scales; ``target_size``
    is the actual generation canvas for ``target`` mode).

    megapixels > 0 replaces core's adapt_canvas with an aspect-preserving area cap
    (down only, per-axis rounded to 32 -- never a squish); 0 keeps core's
    768-short-edge canvas rule; a per-video scale/target spec then multiplies
    that canvas. Returns (has_soundtrack, tokenizer_item, dit_block).
    """
    vh, vw = frames.shape[1], frames.shape[2]
    cw, ch, _factor = ref_video_canvas(vw, vh, megapixels, spec, target_size)
    fr = _resize(frames, cw, ch, "disabled")
    if fr.shape[0] > frame_count:
        fr = fr[:frame_count]
    n = fr.shape[0]
    if n < 5:
        raise ValueError("H3-TED: %s needs at least 5 frames "
                         "(~0.2s at 24 fps)" % (label or "a reference video"))
    while n % 17 != 5:
        n -= 1
    fr = fr[:n]
    z = vae.encode(fr)
    audio_latent, ref_audio_t = None, 0
    if soundtrack is not None:
        audio_latent, ref_audio_t = encode_ref_audio(audio_vae, soundtrack)
    # Qwen sees the video at 2 fps with timestamps, exactly as core presents it
    sample_idx = list(range(0, fr.shape[0], FPS_HINT // 2))
    item = {"type": "video", "data": fr[sample_idx],
            "timestamps": [i / 2.0 for i in range(len(sample_idx))]}
    block = {"kind": "video_audio" if ref_audio_t else "video",
             "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
             "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent}
    return soundtrack is not None, item, block


def encode_ref_audio(audio_vae, audio):
    """Resample to the audio VAE's rate and encode. Mirrors the core reference node."""
    waveform = audio["waveform"]  # [B, C, L]
    sr = audio["sample_rate"]
    vae_sr = getattr(audio_vae, "audio_sample_rate", 32000)
    if sr != vae_sr:
        waveform = h3_audio.resample(waveform, sr, vae_sr)
    z = audio_vae.encode(waveform[:1].movedim(1, -1))  # [1, 32, 2, T]
    return z, z.shape[-1]


def parse_middle_spec(spec, count, frame_count):
    """Parse the middle-frame spec block into one entry per connected middle frame.

    One line per frame, in the order the middle_frame_ slots are filled:

        position, strength[, description]

    `position` is a fraction of the clip when <= 1.0 (0.5 = halfway), or an absolute
    frame number when > 1.0. Anchors are clamped to the interior, since frame 0 and
    the final frame belong to first_frame / last_frame.
    """
    lines = [ln.strip() for ln in spec.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    auto = not lines  # comment-only specs count as auto too (bug-hunt finding)
    if count and not lines:
        # Empty spec: spread the waypoints evenly and keep them loose. Positions are
        # logged rather than left implicit, so it is obvious what was chosen.
        auto = ["%.4f, %s" % ((i + 1) / (count + 1.0), AUTO_MIDDLE_STRENGTH)
                for i in range(count)]
        logging.info("H3-TED: middle_frame_spec empty -- auto-placing %d waypoint(s) "
                     "at %s (strength %s). Fill the spec to override.",
                     count, ", ".join(a.split(",")[0] for a in auto), AUTO_MIDDLE_STRENGTH)
        lines = auto
    if len(lines) != count:
        raise ValueError(
            "H3-TED: middle_frame_spec has %d line(s) but %d middle frame(s) are "
            "connected. They pair up in order, so the counts must match -- or clear the "
            "spec entirely to have the waypoints spaced automatically."
            % (len(lines), count))

    interior_lo, interior_hi = 1, max(1, frame_count - 2)
    out = []
    for i, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",", 2)]
        if len(parts) < 2:
            raise ValueError(
                "H3-TED: middle_frame_spec line %d (%r) needs at least "
                "'position, strength'." % (i + 1, line))
        try:
            pos, strength = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(
                "H3-TED: middle_frame_spec line %d (%r) -- position and strength "
                "must be numbers." % (i + 1, line))
        if not (math.isfinite(pos) and math.isfinite(strength)):
            raise ValueError(
                "H3-TED: middle_frame_spec line %d (%r) -- position and strength "
                "must be finite numbers." % (i + 1, line))
        if not 0.0 <= strength <= 2.0:
            raise ValueError("H3-TED: middle_frame_spec strength on line %d must "
                             "be 0.0-2.0, got %s" % (i + 1, strength))
        # half-UP rounding: banker's collapsed half-frame positions a full frame
        # apart into spurious duplicates (edge-hunt finding). JS mirrors this.
        x = pos * (frame_count - 1) if pos <= 1.0 else pos
        index = int(math.floor(x + 0.5))
        index = min(max(int(index), interior_lo), interior_hi)
        out.append({"index": index, "strength": strength, "slot": i,
                    "text": parts[2].strip() if len(parts) > 2 else ""})

    if len(set(e["index"] for e in out)) != len(out):
        if not auto:
            raise ValueError("H3-TED: two middle frames resolved to the same frame "
                             "index. Spread the positions further apart, or lengthen the clip.")
        # auto-placement must never fail on its own rounding: nudge collisions apart
        used = set()
        for e in out:
            idx = e["index"]
            while idx in used:
                idx += 1
            if idx > interior_hi:
                raise ValueError("H3-TED: clip too short for %d middle frames "
                                 "(only %d interior frame(s)). Lengthen the clip or "
                                 "disconnect some." % (len(out), interior_hi - interior_lo + 1))
            used.add(idx)
            e["index"] = idx
    # line order == slot order; the caller sorts the image/entry pairs by index
    return out


TIMED_TEXT_MODES = ["text only", "rope + text", "rope only"]


def parse_timed_text(spec, frame_count):
    """Parse the timed-text block: one 'position, text' per line, sorted by time."""
    out = []
    for i, raw in enumerate(spec.splitlines()):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",", 1)
        if len(parts) < 2 or not parts[1].strip():
            raise ValueError("H3-TED: timed_text line %d (%r) needs "
                             "'position, some text'." % (i + 1, line))
        try:
            pos = float(parts[0].strip())
        except ValueError:
            raise ValueError("H3-TED: timed_text line %d (%r) -- position must be "
                             "a number (fraction of the clip, or a frame number above 1.0)."
                             % (i + 1, line))
        if not math.isfinite(pos):
            raise ValueError("H3-TED: timed_text line %d (%r) -- position must be "
                             "a finite number." % (i + 1, line))
        x = pos * (frame_count - 1) if pos <= 1.0 else pos
        index = int(math.floor(x + 0.5))
        out.append({"index": min(max(index, 0), frame_count - 1),
                    "text": parts[1].strip()})
    return sorted(out, key=lambda e: e["index"])


def parse_sound_anchors(spec, frame_count):
    """Parse the sound-anchor block: one 'position, file' per line.

    Same position convention as every other spec here: at or below 1.0 it is a
    fraction of the clip, above it a frame number. An optional strength may sit
    between them -- 'position, strength, file' -- so a sound can be a hint rather
    than a fixed event. The file is anything the input folder holds that the
    audio loader understands, and commas in filenames are fine because the
    filename is whatever is left after the leading fields.
    """
    out = []
    for i, raw in enumerate(spec.splitlines()):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) < 2 or not parts[-1].strip():
            raise ValueError("H3-TED: sound_anchors line %d (%r) needs "
                             "'position, file' (or 'position, strength, file')."
                             % (i + 1, line))
        try:
            pos = float(parts[0].strip())
        except ValueError:
            raise ValueError(
                "H3-TED: sound_anchors line %d (%r) -- position must be a "
                "number (fraction of the clip, or a frame number above 1.0)."
                % (i + 1, line))
        if not math.isfinite(pos):
            raise ValueError("H3-TED: sound_anchors line %d (%r) -- position "
                             "must be a finite number." % (i + 1, line))
        strength, rest = 1.0, parts[1:]
        # a numeric second field is a strength; anything else is the filename
        if len(parts) > 2:
            try:
                strength = float(parts[1].strip())
                rest = parts[2:]
            except ValueError:
                pass
        if not math.isfinite(strength) or not (0.0 < strength <= 1.0):
            raise ValueError("H3-TED: sound_anchors line %d (%r) -- strength "
                             "must be above 0 and at most 1.0." % (i + 1, line))
        name = ",".join(rest).strip()
        if not name:
            raise ValueError("H3-TED: sound_anchors line %d (%r) names no file."
                             % (i + 1, line))
        x = pos * (frame_count - 1) if pos <= 1.0 else pos
        index = int(math.floor(x + 0.5))
        out.append({"index": min(max(index, 0), frame_count - 1),
                    "strength": strength, "file": name, "line": i + 1})
    return sorted(out, key=lambda e: e["index"])


def text_ids_fn(clip):
    """The tokenizer's raw text->ids helper, or None if this isn't a MiniMax H3 clip."""
    tok = getattr(clip, "tokenizer", None)
    fn = getattr(tok, "_text_ids", None)
    return fn if callable(fn) else None


def beat_spans(text_ids, full_prompt, fragments):
    """Token spans of each fragment inside full_prompt, as offsets from the sequence end.

    Measured cumulatively rather than by tokenising fragments alone, so tokens that
    merge across a fragment boundary land on the correct side. End-relative because
    the prompt is always emitted last, after the vision blocks -- so these offsets
    hold whatever the images expand to.
    """
    total = len(text_ids(full_prompt))
    spans = []
    for prefix_before, prefix_after in fragments:
        start = len(text_ids(prefix_before))
        stop = len(text_ids(prefix_after))
        if start >= stop or stop > total:
            return None
        spans.append((total - start, total - stop))
    return spans


def weaken_cond_latent(z, strength, seed=LAST_FRAME_NOISE_SEED):
    """Dilute a condition latent toward noise. 1.0 = untouched, 0.0 = pure noise.

    LINEAR blend s*z + (1-s)*noise — the flow-matching forward process, the same
    form core's global noise-aug uses. (The earlier variance-preserving sphere
    blend put sqrt(1-s^2) of noise power in the row — at 0.65 that is 76% noise
    instead of 35%, which the model happily painted as texture distortion.)

    Above 1.0 the latent is amplified instead (no noise added), overdriving the
    model's pull toward the frame.
    """
    if strength >= 1.0:
        return z * strength if strength > 1.0 else z
    z = z.to(torch.float32)
    gen = torch.Generator("cpu").manual_seed(int(seed))
    noise = torch.randn(z.shape, generator=gen, dtype=torch.float32)
    return strength * z + (1.0 - strength) * noise.to(z.device)


def flow_blend(z, a, seed):
    """a*z + (1-a)*noise: the flow forward at time a, role-pinned seed.

    Used with the per-row label patch: the row's modulation timestep becomes a,
    so the model reads the noise as UNCERTAINTY (in-distribution) instead of
    content. a = strength * VISUAL_COND_TIMESTEP.
    """
    if a >= 1.0:
        return z
    z = z.to(torch.float32)
    gen = torch.Generator("cpu").manual_seed(int(seed))
    noise = torch.randn(z.shape, generator=gen, dtype=torch.float32)
    return a * z + (1.0 - a) * noise.to(z.device)


def _announce_head(span, trim):
    """Tell the editor where this render's delivered content actually starts.

    `span` is how many frames repeat the source; `trim` is where to cut, which is
    further in by the safe-tail bridge. Neither is derivable from the widgets --
    phase alignment and the bridge are both decided against the source at render
    time. Best effort: headless, or a frontend that is not listening, simply
    misses it and falls back to its own estimate.
    """
    try:
        from server import PromptServer

        PromptServer.instance.send_sync(
            "h3ted.head", {"frames": int(span), "trim": int(trim)})
    except Exception:
        logging.debug("H3-TED: could not announce the head length",
                      exc_info=True)


def row_aug_ready():
    """Per-row labels need BOTH halves, so both are asked for here.

    h3_row_aug_patch teaches the DiT to read a per-block label list;
    extra_conds_patch is what BUILDS that list out of the keyframe and reference
    blocks. With only the first, a caller would blend a latent down to 0.7 and
    then hand the model a row still labelled 0.999 -- "a clean image full of
    static", which is the distortion this whole mechanism exists to avoid. One
    of them missing has to mean "fall back to the variance-preserving blend",
    not "do half of it".

    Turbo is included: its rebuilt adaln E-grid interpolates at arbitrary
    timesteps and turbo_compat's correct_unique_t feeds it the per-row values,
    while segment assignment comes from the same patched _forward table.
    """
    return h3_row_aug_patch.install() and extra_conds_patch.install()


class H3TED(io.ComfyNode):
    """t2va and fl2va with an independent strength dial on each keyframe."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            # Internal id stays H3-TED so workflows saved before the
            # H3-TED rename keep loading. Only the folder / display name changed.
            node_id="H3DirectorPlus",
            display_name="ComfyUI H3-TED (Timeline Editor)",
            category="model/conditioning/minimax",
            description="ComfyUI H3-TED (Timeline Editor) - an H3 director node with a full timeline editor, optional internal render path and finishing passes (RelayHires, AnimeCadence, FastDerope, ResCascade, De-Smear), each behind its own toggle.",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip="Frame count at 24 fps, snapped up to the model's 17k+5 grid (124 = ~5s; trained range is ~124-362, longer is untested)"),
                io.Float.Input("first_frame_strength", default=1.0, min=0.0, max=2.0, step=0.05,
                    tooltip="How hard the start frame is enforced. 1.0 matches the stock node (opens exactly on the frame). Lower values dilute the start keyframe toward noise so it reads as a direction rather than a fixed opening -- useful when the first frame is a rough comp or the wrong crop, or to let the model reinterpret the subject. Note the start frame also sets the shot's geometry, so it usually wants a higher value than the end frame. Above 1.0 amplifies the latent and overdrives adherence. No effect unless a first frame is connected or file-picked."),
                io.Float.Input("last_frame_strength", default=1.0, min=0.0, max=2.0, step=0.05,
                    tooltip="How hard the end frame is enforced. 1.0 matches the stock node (lands on the frame). Lower values dilute the end keyframe toward noise so it reads as a direction rather than a destination -- 0.6-0.8 keeps composition and colour while freeing the motion, 0.3-0.5 is a loose hint, 0.0 ignores it. Above 1.0 amplifies the latent and overdrives adherence. No effect unless a last frame is connected or file-picked."),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                io.String.Input("first_frame_file", default="",
                    tooltip="Load the first frame straight from the input folder (the timeline UI's picker writes this). Ignored when the first_frame socket is connected -- sockets always win, so Zoom & Pan / graph sources keep working."),
                io.String.Input("last_frame_file", default="",
                    tooltip="Load the last frame straight from the input folder. Ignored when the last_frame socket is connected."),
                io.String.Input("middle_frame_files", multiline=True, default="",
                    tooltip="Extra middle frames loaded straight from the input folder, one filename per line (the timeline UI's picker writes this). These come AFTER any connected middle_frame_ sockets in the ordering that middle_frame_spec lines pair with. File-based frames can't take ref masks."),
                io.String.Input("ref_image_files", multiline=True, default="",
                    tooltip="Extra reference images loaded straight from the input folder, one filename per line. These come AFTER any connected ref_image_ sockets in the ordering ref_spec pairs with. File-based references can't take ref masks (masks pair with socket slots)."),
                io.String.Input("ref_video_spec", multiline=True, default="",
                    tooltip="OPTIONAL. One strength per reference video, in sockets-then-files order. Empty = 1.0. Applies to the video latent AND its soundtrack together."),
                io.String.Input("ref_video_files", multiline=True, default="",
                    tooltip="Reference videos loaded straight from the input/output folder, one filename per line (mp4/webm/mov -- the editor's picker writes this, and 'name [output]' chains from a previous render). Resampled to 24 fps, capped at 15s; an embedded soundtrack is used automatically (needs audio_vae)."),
                io.Float.Input("ref_video_megapixels", default=0.0, min=0.0, max=4.0, step=0.05,
                    tooltip="Optional area cap for reference video frames, e.g. 0.4. Aspect-preserving (never a squish), down-only, per-axis rounded to the model's 32px grid. 0 = core's 768-short-edge canvas rule. Video reference rows ride through EVERY sampling step multiplied by their duration, so this is the single biggest speed dial in the pack."),
                io.Autogrow.Input("ref_videos", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_video", tooltip="Reference video frames at 24 fps (2-15s), e.g. from a video loader. Conditions motion/identity for the whole clip; cite as <Video N> in the prompt."),
                        prefix="ref_video_", min=0, max=3)),
                io.Autogrow.Input("ref_video_audios", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_video_audio", tooltip="Soundtrack of the SAME-NUMBERED ref_video socket (ref_video_audio_0 pairs with ref_video_0)."),
                        prefix="ref_video_audio_", min=0, max=3)),
                io.String.Input("ref_audio_files", multiline=True, default="",
                    tooltip="Reference audio loaded straight from the input folder, one filename per line (wav/mp3/m4a/flac -- the editor's picker and mic recorder write this). These come AFTER any connected ref_audio_ sockets. Needs audio_vae connected, like all reference audio."),
                io.String.Input("first_frame_crop", default="",
                    tooltip="Optional framing for the first frame: 'center_x, center_y, zoom' (set by the editor's framing tool). The crop window is locked to the generation's aspect, so what the model sees is exactly what you framed -- no stretch, no blind centre-crop. Empty or '-' = whole image."),
                io.String.Input("last_frame_crop", default="",
                    tooltip="Optional framing for the last frame, same format as first_frame_crop."),
                io.String.Input("middle_frame_crops", multiline=True, default="",
                    tooltip="Optional framing per middle frame, one line per image in the same sockets-then-files order as middle_frame_spec: 'center_x, center_y, zoom' or '-' for none. Windows are locked to the generation's aspect."),
                io.String.Input("ref_image_crops", multiline=True, default="",
                    tooltip="Optional framing per reference image, one line per image in the same order as ref_spec: 'center_x, center_y, zoom' or '-'. Reference windows keep the SOURCE aspect (pure zoom/pan) -- references aren't resized to the canvas, so there is no aspect to match, just content to choose."),
                io.String.Input("middle_frame_spec", multiline=True, default="",
                    tooltip="OPTIONAL. Leave empty and connected middle frames are spaced evenly through the clip at strength 0.6 (the positions chosen are printed to the log).\n\nTo place them yourself, one line per connected middle frame, paired in slot order:\n\n    position, strength[, description]\n\nposition is a fraction of the clip (0.5 = halfway) or an absolute frame number if above 1.0. strength works exactly like the first/last dials. description is optional -- it is appended to the prompt as a labelled '<Picture N> at N.Ns: ...' note so the text encoder knows what that frame is meant to show.\n\nExample:\n    0.33, 0.7, boat halfway out of frame\n    0.66, 0.6, boat near the horizon\n\nEither fill in a line for every frame or leave it completely empty -- a partial spec is ambiguous and will error. Lines starting with # are ignored. EXPERIMENTAL: H3 is trained on first/last anchors only."),
                io.String.Input("timed_text", multiline=True, default="",
                    tooltip="EXPERIMENTAL. Beats of description pinned to moments in the clip, one per line:\n\n    position, what happens\n\nposition is a fraction of the clip (0.5 = halfway) or an absolute frame number above 1.0. No image needed -- this is text, not a keyframe.\n\nExample:\n    0.2, the boat pulls away from the dock\n    0.8, only wake remains on the water\n\nSee timed_text_mode for how the timing is delivered. Lines starting with # are ignored."),
                io.Combo.Input("timed_text_mode", options=TIMED_TEXT_MODES, default="text only",
                    tooltip="How timed_text beats reach the model.\n\n'text only' (default, safe): appended as plain prose, 'At 2.0 seconds: the boat pulls away.' Pure prompting -- the model has seen <N.N seconds> labels in its reference-video training, so this vocabulary is familiar. No patching.\n\n'rope + text': the same prose, but the beat's tokens are ALSO moved onto the video timeline so RoPE places them at that moment. Degrades gracefully to 'text only' if the positional trick does nothing.\n\n'rope only': positions moved, no time words. The purest test of whether the mechanism works -- and the most likely to simply fail.\n\nThe rope modes are a real distribution violation: text has occupied its own coordinate range in every sample the model ever saw. Try 'text only' first."),
                io.String.Input("ref_spec", multiline=True, default="",
                    tooltip="OPTIONAL. One strength per connected reference image, in slot order. Leave empty for 1.0 (a firm identity lock). Lower values soften the reference into a suggestion -- 0.7 keeps the likeness while letting the model adapt pose and lighting.\n\nExample:\n    1.0\n    0.7\n\nEither one line per image or completely empty."),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                    tooltip="Reference image sizing. 'match' scales each reference (down only, keeping aspect) to the generation's pixel area. 'max' uses the reference pipeline's 2048px short edge for best identity fidelity. Reference rows ride through EVERY sampling step, so 'max' can be several times slower. Ignored when ref_megapixels is set."),
                io.Float.Input("ref_megapixels", default=0.0, min=0.0, max=8.0, step=0.05,
                    tooltip="Optional area cap for reference images, in megapixels -- e.g. 0.4. Overrides ref_image_size when above 0, scaling each reference down (never up) to at most this many pixels, so no external resize nodes are needed. Keyframe inputs never need capping: they are always fitted to the generation canvas anyway (aspect-preserving cover-crop). 0 = off."),
                io.Float.Input("ref_audio_strength", default=1.0, min=0.0, max=2.0, step=0.05,
                    tooltip="Strength for every connected reference audio. 1.0 is a firm lock on the voice/sound character; lower loosens it. Note H3 leaves audio conditioning completely clean by default (its audio_cond_noise_aug is 1.0, i.e. no noise at all), so this dial is the only way to soften an audio reference."),
                io.Vae.Input("audio_vae", optional=True,
                    tooltip="The MiniMax H3 audio VAE. Required only when a reference audio is connected."),
                io.Autogrow.Input("ref_images", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_image", tooltip="Identity/subject reference for the whole clip -- not tied to a moment. Refer to it in the prompt by its <Picture N> number (printed to the log when you run)."),
                        prefix="ref_image_", min=0, max=4)),
                io.Boolean.Input("mask_ref_pixels", default=False,
                    tooltip="What a reference mask applies to.\n\nOFF (default): only the condition latent is masked. The text encoder still sees the whole reference photo, so it can describe the background -- conservative, and the usual choice.\n\nON: the excluded area is also greyed out in the image handed to the text encoder, so it describes only the kept region. More consistent, but the encoder sees a hard-edged cutout, which it may read oddly."),
                # -- NEW WIDGET INPUTS GO HERE, AT THE END, ALWAYS. The frontend
                # serializes widgets_values positionally; inserting a widget
                # mid-list scrambles every older save (bug-hunt wave 3 finding).
                io.String.Input("ref_video_crops", multiline=True, default="",
                    tooltip="Optional framing per reference video, one line per video in the same sockets-then-files order as ref_video_spec: 'center_x, center_y, zoom' or '-'. The window keeps the SOURCE aspect (pure zoom/pan into the footage) and applies before sizing, so the MP cap operates on the cropped region. Set by the editor's framing tool -- essential when continuing a clip of a different aspect."),
                io.String.Input("v2v_video_file", default="",
                    tooltip="Video-to-video source loaded straight from the input/output folder (the editor's v2v bar writes this; 'name [output]' restyles a previous render). When set (or when v2v_images is connected), the node's LATENT output becomes this footage encoded for partial denoise instead of an empty latent -- sample at denoise 0.3-0.7 to restyle while keeping the motion. The clip length follows the footage; the length widget is ignored. EXPERIMENTAL."),
                io.Float.Input("v2v_start_seconds", default=0.0, min=0.0, max=10000.0, step=0.1,
                    tooltip="Restyle only a section of the v2v source: start, in seconds."),
                io.Float.Input("v2v_end_seconds", default=0.0, min=0.0, max=10000.0, step=0.1,
                    tooltip="Section end in seconds; 0 = to the end of the source."),
                io.Float.Input("v2v_denoise", default=0.55, min=0.0, max=1.0, step=0.05,
                    tooltip="The v2v restyle amount, as a VALUE THIS NODE EMITS (third output): wire it to H3 Basic Scheduler's denoise input -> SamplerCustom/sigmas, and the editor's v2v bar controls the whole restyle. Has no effect on this node's own outputs otherwise; with a plain KSampler just set its denoise to match. ~0.3 barely touches the footage, 0.4-0.7 restyles keeping motion, 1.0 ignores it.\n\nWith NO v2v source connected the output is forced to 1.0, since the latent is then an empty one that must denoise in full -- so the same wired graph does normal generation and restyles without rewiring."),
                io.String.Input("v2v_crop", default="",
                    tooltip="Optional framing for the v2v source: 'center_x, center_y, zoom' (the editor's v2v ⛶ writes this). The window is locked to the width x height widgets' aspect and the footage is resized to exactly that canvas -- so WITH a framing, width/height matter again (reframe landscape footage into a vertical clip, etc.). Without one, the canvas follows the footage and width/height are ignored."),
                io.String.Input("motion_context_file", default="",
                    tooltip="Continue WITH MOTION from this video (input/output folder; 'name [output]' chains from a previous render -- the editor's ⏭▶ writes this). Its tail frames are pinned at the head of the new clip ON ITS OWN TIMELINE, so instantaneous motion carries through the join instead of being re-decided from a still, and the tail audio is continued as the same waveform rather than imitated. The pinned frames come back at the start of the render; the editor trims them automatically when the clip joins the reel. When set, first_frame is ignored (the context IS the opening). Technique credit: ComfyUI-H3-Motion-Context."),
                io.Float.Input("motion_context_end_seconds", default=0.0, min=0.0, max=10000.0, step=0.1,
                    tooltip="Continue from this moment of the context video, in seconds (0 = its end). The reel's ⏭▶ passes the card's out-trim, so the join lands exactly at the cut."),
                io.Int.Input("motion_context_frames", default=22, min=1, max=39,
                    tooltip="How many tail frames to pin. The video VAE only distinguishes runs of 5, 22 and 39 -- anything else snaps DOWN to the nearest. 22 (default) is nearly seamless; 5 is just barely fluid but much cheaper; 39 is untested. Every pinned row rides through all sampling steps, so this is also a speed dial."),
                io.Int.Input("motion_context_audio_frames", default=22, min=0, max=240,
                    tooltip="Tail AUDIO to pin, in frames at 24 fps, END-ALIGNED with the pinned video so both finish at the join -- the model continues the actual waveform (same recording) instead of playing a sound-alike. 0 = no audio context. Needs audio_vae when above 0 and the context video has sound. 22 overlays the video window exactly (the tested configuration)."),
                io.Float.Input("v2v_noise", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip="Scramble the v2v footage BEFORE sampling: the latent is blended toward noise by this fraction (0 = untouched footage). This is the dial for 'the restyle keeps handing me back the same material'. Raising denoise alone often can't break it: the footage's structure is CORRELATED across frames while the sampler's noise is not, so the model integrates the source back out of the noise. Destroying the structure up front is the one thing it cannot undo. 0.3-0.6 keeps timing and rough motion while freeing content."),
                io.Float.Input("v2v_noise_declare", default=1.0, min=0.0, max=1.0, step=0.05,
                    tooltip="How much of v2v_noise is DECLARED to the sampler through the v2v_denoise output (the sigma dial).\n\n1.0 (default, safe): the emitted denoise is raised so the schedule starts where the latent actually is -- clean output, and the net effect is like a higher denoise except the source structure is genuinely gone rather than merely diluted.\n\nBelow 1.0: the sampler is told the latent is cleaner than it really is, so it commits fewer/gentler steps over already-scrambled content -- the furthest you can get from the source, at the cost of grain if you push it (undeclared noise has to land somewhere).\n\nNeeds the v2v_denoise output wired to H3 Basic Scheduler, and does nothing unless v2v_noise is above 0."),
                io.Boolean.Input("motion_context_reuse_latent", default=True,
                    tooltip="When the clip you're continuing is a render THIS SESSION just made, pin its latent directly instead of decoding the file and re-encoding it. That removes a whole VAE round trip per link -- the loss that compounds and softens a long chain -- and pins the model's own output rather than a lossy copy of it. Falls back to re-encoding automatically, with the reason in the log, whenever the cached latent isn't the right clip, canvas or cut point. Only the tail is held in memory (a few MB). Turn off to force the file path."),
                io.Boolean.Input("motion_context_anchor_brightness", default=True,
                    tooltip="ON by default. Stops a chain's brightness drifting, by correcting the CONDITIONING instead of the finished pixels.\n\nThe pinned context is what the model matches, so before pinning it the node measures what the previous render actually came out at and nudges the context by the error against the chain's anchor, taken from its first link. Nothing assumes how much a link drifts: 0.5% drift gets a 0.5% correction, 4% gets 4%, and if the model only partly follows the nudge the residue is corrected next link -- it converges instead of accumulating.\n\nMeasured in PIXELS off the previous render, so it works whether or not the latent cache hit -- and per region, since a sky that drifts while the road doesn't is a case one number cannot express.\n\nCosts nothing (an add on a tensor already in memory), never touches finished pixels (so no clipped highlights and no clip paying for the ones before it), and it fixes the render FILES, not just the export. Clamped to +-0.08 so a deliberate lighting change isn't fought; clear the reel to re-anchor.\n\nTurn it off to render exactly what the model produces."),
                io.Float.Input("motion_context_strength", default=0.92, min=0.0, max=1.0, step=0.01,
                    tooltip="How hard the pinned context frames are enforced.\n\n1.0 is ground truth: the model reproduces them exactly. Seamless -- and it also copies any artifact they carry, so blockiness compounds down a chain (measured: a 16px grid climbing to +21% over six links, every link worse than the last).\n\nBelow 1.0 the pinned rows are read as a reference at that noise level rather than clean content, so the model REGENERATES the region guided by the previous clip instead of duplicating it. Motion, framing and colour carry over; accumulated artifacts don't. 0.92 is the default because it was measured to flatten that grid completely -- the same six-link test ended BELOW its first clip, and a one-off bad frame self-corrected in a single link instead of propagating. Below ~0.7 the join itself starts to drift.\n\nUses the same flow-blend and per-row timestep labelling as the keyframe strength dials."),
                io.Float.Input("motion_scale", default=1.0, min=0.1, max=4.0, step=0.05,
                    tooltip="Speed dial for the model's CLOCK, as a direct dial rather than a hint. The editor exposes this as the right-click Speed Curve (on any clip); motion_scale stays compatible with raw specs and saved workflows.\n\nEvery other motion control describes what should happen. This one rescales the video RoPE time coordinates -- widening the gaps tells the model more time passes, so more has to change. Content, prompt and keyframes are untouched, and the target audio rows ride the same warped clock so picture and generated sound stay aligned. The output length never changes.\n\n1.0 = stock, and the timeline is left byte-for-byte alone. 1.3 packs about a third more movement into the same frames; 0.7 slows the whole clip down. Roughly 0.8-1.3 stays close to what the model was trained on; further out is increasingly out of distribution. Slow motion makes the generated soundtrack slower/lower (not a pitch-preserving stretch)."),
                io.String.Input("motion_curve", multiline=True, default="",
                    tooltip="OPTIONAL, needs no motion_scale. Vary the speed ACROSS the clip instead of applying one value to all of it -- normally edited with the right-click Speed Curve (click any clip), one control point per line:\n\n    position, speed\n\nposition is a fraction of the clip (0.5 = halfway) or an absolute frame number above 1.0. speed is the same dial as motion_scale at that moment. Between two points the speed ramps linearly; before the first and after the last it is held flat.\n\nExample -- settle, then accelerate away:\n    0.0, 0.6\n    0.5, 0.8\n    1.0, 1.8\n\nSpeeds multiply with motion_scale, so leave that at 1.0 unless you want to push the whole curve at once. Picture and target audio both follow the curve; output length stays fixed. Speeding a section up also pushes everything after it later in the clip's time -- that is what a time axis does. Lines starting with # are ignored."),
                io.String.Input("sound_anchors", multiline=True, default="",
                    tooltip="EXPERIMENTAL. Pin a SOUND at a moment of the clip -- one line per anchor:\n\n    position, file\n    position, strength, file\n\nposition is a fraction of the clip (0.5 = halfway) or an absolute frame number above 1.0; file is an audio file in the input folder. The sound is anchored AT that frame and runs forward from it, so the model generates the picture that goes with it: a door slam at 2.4s, a phone starting to ring, a line of dialogue landing on a cut.\n\nThis is not the same as the reel's fx lanes, which mix a sample over the finished video. This one is a CONDITION -- the model hears it while rendering and the picture responds. It also occupies audio rows for its whole length, so keep the files short.\n\nstrength below 1.0 makes it a hint rather than a fixed event (same flow-blend and per-row labelling as the keyframe strengths). Needs audio_vae, and a ComfyUI new enough to anchor audio at a frame (it is skipped with a warning otherwise). Lines starting with # are ignored."),
                io.Autogrow.Input("ref_masks", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Mask.Input("ref_mask", tooltip="Optional mask for the SAME-NUMBERED ref_image (ref_mask_0 masks ref_image_0). White keeps the reference at its full strength, black dilutes it to noise. Use it to take just a face or a subject from a busy photo. Note the masked-out area still costs the same compute -- it loses influence, not sequence rows."),
                        prefix="ref_mask_", min=0, max=4)),
                io.Autogrow.Input("ref_audios", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_audio", tooltip="Standalone reference audio for the whole clip -- a voice, a room tone, a music bed. Needs audio_vae connected. Refer to it in the prompt as <Audio N> (printed to the log when you run)."),
                        prefix="ref_audio_", min=0, max=3)),
                io.Autogrow.Input("middle_frames", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("middle_frame", tooltip="A waypoint the clip passes through. Position and strength come from the matching line of middle_frame_spec."),
                        prefix="middle_frame_", min=0, max=4)),
                io.Image.Input("v2v_images", optional=True,
                    tooltip="Video-to-video source frames from the graph (wins over v2v_video_file). The LATENT output becomes this footage encoded for partial denoise."),
                io.Audio.Input("v2v_audio", optional=True,
                    tooltip="Soundtrack for the v2v source (wins over a file's embedded audio). Needs audio_vae."),
                # ---- H3-TED ----------------------------------------
                # Everything below is NEW in this pack. The four socket inputs
                # turn the node into a one-stop renderer: connect model +
                # sampler + sigmas + noise and the node samples, decodes and
                # (optionally) runs the adapted passes itself, returning final
                # IMAGE/AUDIO. Leave them unconnected and the node behaves
                # exactly like the H3 Studio director (cond/latent/denoise).
                io.Model.Input("model", optional=True,
                    tooltip="H3-TED: wire the H3 model here together with sampler, sigmas and noise to sample and decode inside this node. All four (or none) must be connected."),
                io.Sampler.Input("sampler", optional=True,
                    tooltip="H3-TED: sampler used for the internal render. Pair with model, sigmas and noise."),
                io.Sigmas.Input("sigmas", optional=True,
                    tooltip="H3-TED: the sigma schedule for the internal render (e.g. H3 Basic Scheduler). Pair with model, sampler and noise."),
                io.Noise.Input("noise", optional=True,
                    tooltip="H3-TED: the noise object for the internal render (e.g. RandomNoise). Its seed also drives the detail/re-render passes."),
                io.Boolean.Input("anime_cadence", default=False,
                    tooltip="AnimeCadence (adapted): after decoding, hold each drawing for 2-3 frames so the clip animates on twos/threes instead of every frame. Only applies when the internal render runs."),
                io.Combo.Input("cadence_mode", options=["twos", "threes", "fours", "h3_token_twos", "h3_token_fours", "auto", "adaptive", "ones", "auto_twos", "auto_threes"], default="twos",
                    tooltip="AnimeCadence mode. twos/threes/fours hold a drawing for that many frames; h3_token_* align the holds to H3's latent token grid (good before a v2v re-encode); auto follows the cadence the clip already has (needs >= 3 frames per shot, shorter shots stay on ones); auto_twos/auto_threes follow the clip but choose only that hold length per shot; adaptive holds until the picture has moved far enough. Cuts always split holds."),
                io.Combo.Input("cadence_pick", options=["sharpest", "first", "middle"], default="sharpest",
                    tooltip="Which source frame becomes the held drawing. sharpest keeps the crispest line art and skips smeared in-betweens; first keeps one-frame impact flashes; middle uses the center of the slot."),
                io.Float.Input("cadence_sensitivity", default=1.0, min=0.1, max=10.0, step=0.05,
                    tooltip="AnimeCadence adaptive mode only: higher starts a new drawing sooner."),
                io.Boolean.Input("relay_hires", default=False,
                    tooltip="RelayHires (adapted): after the first render, upscale the decoded frames, re-encode them, and run a short low-sigma detail pass so H3 redraws detail at the larger size (no AnimeSR weights needed)."),
                io.Float.Input("hires_scale", default=1.5, min=1.0, max=3.0, step=0.05,
                    tooltip="RelayHires: factor applied to the pass-1 resolution before the detail pass (1.5 = 150%). Snapped to the model's 32px grid."),
                io.Float.Input("hires_sigma", default=0.6, min=0.05, max=0.95, step=0.05,
                    tooltip="RelayHires: sigma the detail pass starts from. 0.60 is the 0.5 MP take recipe; 0.45 is recommended from a 1 MP pass. Lower = closer to the upscaled pass-1 frames, higher = more redraw."),
                io.Int.Input("hires_steps", default=2, min=1, max=20,
                    tooltip="RelayHires: number of steps in the detail pass (the pack ships one; two is a little smoother)."),
                io.Boolean.Input("res_cascade", default=False,
                    tooltip="ResCascade (adapted): change resolution part-way through the internal render. The sampler stops at the split sigma; the clean x0 prediction and the flow noise are resized separately (bicubic up / area down, noise variance-preserving) and recomposed at the same sigma, so sampling continues on the same trajectory. Audio is resolution-independent."),
                io.Float.Input("cascade_split", default=0.5, min=0.05, max=0.95, step=0.05,
                    tooltip="ResCascade: fraction of the schedule completed before the resize (0.5 = halfway)."),
                io.Float.Input("cascade_scale", default=1.5, min=0.5, max=3.0, step=0.05,
                    tooltip="ResCascade: latent resize factor at the split (1.5 = 150% width and height). The clean x0 prediction and flow noise are resized separately: x0 bicubic up / area down, noise variance-preserving so it stays white noise at the new size."),
                io.Boolean.Input("fast_derope", default=False,
                    tooltip="FastDerope / De-rope (adapted): fast-motion cleanup. Finds sustained fast motion per shot (camera motion and shot cuts excluded; a burst never leaks into a still neighbouring shot), blends nearby frames over them, runs a short redraw pass, matches the redraw's exposure per shot and splices the redrawn frames back with a cut-locked blended edge and optional static-background lock. In the timeline editor, presets (Light / Balanced / High / Auto / Manual) fill these dials."),
                io.Float.Input("derope_threshold", default=0.09, min=0.0, max=2.0, step=0.005,
                    tooltip="FastDerope motion trigger: how fast motion must be in a 4-frame burst before it is redrawn, in frame widths per frame (camera motion removed when OpenCV is available). Lower catches more action; dialogue/dance <= 0.08; punches/crashes 0.10-0.60."),
                io.Float.Input("derope_sigma", default=0.45, min=0.05, max=0.9, step=0.05,
                    tooltip="FastDerope redraw strength (sigma): how freely the redraw pass changes the flagged frames. Lower keeps more of the existing frames (subtle cleanup); higher redraws more freely (stronger correction)."),
                io.Int.Input("derope_steps", default=4, min=1, max=20,
                    tooltip="FastDerope redraw steps: number of sampler steps in the short redraw pass. More steps refine the redrawn frames more, at extra compute."),
                io.Int.Input("derope_feather", default=3, min=0, max=24,
                    tooltip="FastDerope edge blend: frames on each side of a redrawn burst that crossfade back into the original, so the splice does not pop."),
                io.Float.Input("res_multiplier", default=1.0, min=0.1, max=5.0, step=0.05,
                    tooltip="H3-TED: resolution multiplier. The width x height widgets stay the BASE size shown in the editor; the canvas actually generated (and the size keyframes/references are fitted to) is base x this, rounded to the model's 32px grid. 0.5 turns 1024x1024 into 512x512, 2.0 doubles it. 1.0 = off. This is the fastest way to trade detail for speed without losing your saved composition."),
                io.Boolean.Input("context_windows", optional=True, default=False,
                    tooltip="CONTEXT WINDOWS (port of ComfyUI's MiniMax H3 Context Windows node): sample long clips in overlapping temporal windows instead of one pass, keeping picture and audio in sync on H3's 17-frame chunk grid. Only applies when the internal render runs (model + sampler + sigmas + noise all connected). Does nothing while the whole clip fits one window; the log reports the window count and grid."),
                io.Int.Input("context_length", optional=True, default=124, min=22, max=nodes.MAX_RESOLUTION, step=17,
                    tooltip="Context Windows: length of one window in real frames. Must be 17*n + 5 (124 = 7 chunks, about 5.2s at 24 fps). Off-grid values floor to H3's chunk grid."),
                io.Int.Input("context_overlap", optional=True, default=39, min=5, max=nodes.MAX_RESOLUTION, step=17,
                    tooltip="Context Windows: overlap between neighbouring windows in real frames. Must be 17*n + 5 (39 = 2 chunks). Off-grid values floor to H3's chunk grid; clamped below the window length so consecutive windows always advance."),
                io.Combo.Input("context_fuse_method", optional=True, options=["pyramid", "relative", "flat", "overlap-linear"], default="pyramid",
                    tooltip="Context Windows: how per-window results are fused back into the full clip. pyramid weights the middle of each window highest (default); relative feathers by relative bias; flat weights every frame equally; overlap-linear blends only the overlap ramps."),
                io.Boolean.Input("context_freenoise", optional=True, default=True,
                    tooltip="Context Windows: shuffle noise across windows (FreeNoise) so adjacent windows see fresh noise instead of a repeated pattern, improving window blending. Ignored when context_sequential_steps is above 0."),
                io.Boolean.Input("context_split_conds", optional=True, default=False,
                    tooltip="Context Windows: when several conditionings exist, hand each window the conditioning whose region matches the window's center (ComfyUI's split_conds_to_windows). The director normally sends one positive conditioning, so this rarely matters."),
                io.Int.Input("context_sequential_steps", optional=True, default=0, min=0, max=10000,
                    tooltip="Context Windows: 0 (default) samples every step jointly over the windows. Above 0 samples the first N steps window by window, each continuing from the end of the previous one, then finishes the remaining steps jointly on the assembled clip. Keeps long text-to-video shots continuous and replaces FreeNoise."),
                io.Int.Input("context_carry_frames", optional=True, default=5, min=5, max=nodes.MAX_RESOLUTION, step=17,
                    tooltip="Context Windows: frames at the end of the previous window kept fixed in each subsequent window during the sequential steps. Must be 17*n + 5; off-grid values floor to H3's chunk grid; values at or above the overlap keep the whole overlap."),
                # ---- De-Smear (latent temporal repair) ------------------------
                # Appended at the very end: widgets_values is positional.
                io.Boolean.Input("desmear_enabled", optional=True, default=False,
                    tooltip="De-Smear / De-Rope (latent temporal repair): detects fast-motion 17-frame H3 blocks directly in the video latent, expands only those blocks in time (1x/2x/3x/4x), stretches Pass-1 audio onto the same clock, runs a short repair pass on the active motion window (2 steps by default) and decodes on the hold map back to the original 24 fps clock. Uses whichever temporal upscaler checkpoint is selected in desmear_model from ComfyUI/models/h3_temporal_models/ (V3-A recommended; V2, V1 and compatible drop-in .safetensors versions are auto-detected). Internal render only; calm clips skip automatically. Spatial upscaling stays in RelayHires / ResCascade - this pass works at spatial scale 1.0 and runs before them."),
                io.Combo.Input("desmear_model", options=(
                        _desmear_models() or ["none"]),
                    default=_pick_default_desmear_model(_desmear_models()),
                    tooltip="Temporal latent upscaler checkpoint in ComfyUI/models/h3_temporal_models/. Any compatible drop-in version (V3-A, experimental V3-B, V2, V1 or a newer .safetensors dropped into that folder) appears here and is auto-detected by architecture; the default prefers V3-A, then V2, then V1. Restart ComfyUI after adding a file. Only used when desmear_enabled is on."),
                io.Combo.Input("desmear_motion_mode", options=DESMEAR_MOTION_MODES,
                    default="auto adaptive 4x (1x/2x/3x/4x)",
                    tooltip="Which H3 blocks to expand in time. auto adaptive 4x: 1x calm (skipped) / 2x moderate / 3x fast / 4x extreme bursts. auto adaptive 3x caps at 3x. auto 2x/3x/4x applies that dilation to detected hot blocks. full 2x/3x/4x expands the whole clip (useful for fast global camera pans that adaptive foreground detection misses)."),
                io.Int.Input("desmear_steps", optional=True, default=2, min=1, max=8,
                    tooltip="Steps in the short Pass-2 repair on the cropped motion window. 2 is the default distilled recipe; 1 is faster (V3 closes much of the 1-vs-2-step gap); raise to 4-5 if your wired H3 model is not distilled and the repaired frames look soft. More steps cost more time."),
                io.Float.Input("desmear_sharpen", optional=True, default=0.0, min=0.0, max=0.6, step=0.02,
                    tooltip="Norm-preserving 2D latent unsharp mask applied to the expanded latent before Pass 2 (0.0 = off by default; 0.04-0.08 is a subtle detail lift). Preserves each token's 24-D norm so latents stay on the H3 VAE manifold."),
                # ---- V2V & Motion Transfer / optional TARA + LoRA ------------
                # Appended at the very end: widgets_values is positional.
                io.Combo.Input("motion_transfer_mode", options=h3_motion_ext.MOTION_TRANSFER_MODES, default="off",
                    tooltip="Motion Transfer mode. off: no motion-transfer helpers (reference videos still work as ordinary H3 references). native: stock H3 reference-video motion transfer + prompt (no LoRA or TARA needed). tara: TARA-H3 temporal alignment on the selected motion guide (optional companion pack). native + tara: explicitly combine native reference conditioning with TARA. If TARA is missing, fails, or conflicts with V2V / Motion Context, base H3 motion transfer continues with a log warning."),
                io.Int.Input("motion_video_index", default=1, min=1, max=3,
                    tooltip="Which reference video is the motion guide, as TARA's 1-based <Video N> number (sockets + files order). Only used when TARA is active."),
                io.String.Input("ref_video_ranges", multiline=True, default="",
                    tooltip="OPTIONAL. Per-reference-video trim ranges, one line per video in the same sockets-then-files order as ref_video_spec: 'start, end' in seconds, 'start' to the clip end, or '-' for the whole clip. The trim is applied before framing/cropping and the 15s reference cap. Written by the V2V & Motion Transfer track."),
                io.Boolean.Input("motion_transfer_lora", default=False,
                    tooltip="Apply the optional Motion Transfer v2 LoRA (see motion_transfer_lora_name) on the model. Off by default. Only active when Motion Transfer mode is not off; base H3 motion transfer works without it. The pinned row also appears in the LoRA Manager."),
                io.Combo.Input("motion_transfer_lora_name",
                    options=h3_motion_ext.motion_lora_options(),
                    default=h3_motion_ext.pick_default_motion_lora(h3_motion_ext.motion_lora_options()),
                    tooltip="Motion Transfer LoRA checkpoint from ComfyUI/models/loras (the lettered v2 ref2va LoRA is preferred). 'none' means no matching LoRA was found; base H3 motion transfer still works."),
                io.Float.Input("motion_transfer_lora_strength", default=1.0, min=0.0, max=2.0, step=0.05,
                    tooltip="Strength for the optional Motion Transfer v2 LoRA."),
                io.Combo.Input("tara_reference_mode", options=h3_motion_ext.TARA_REFERENCE_MODES,
                    default=h3_motion_ext.TARA_DEFAULTS["reference_mode"],
                    tooltip="TARA-H3 reference mode. redistribute (any LoRA) is the default and works with base H3 or Motion Transfer v2; bias only (any LoRA) copies the guide more; content (TARA LoRA) is only for a TARA-trained LoRA. Ignored when TARA is not active."),
                io.Float.Input("tara_strength", default=h3_motion_ext.TARA_DEFAULTS["strength"], min=0.0, max=20.0, step=0.1,
                    tooltip="TARA temporal alignment strength. 2.0 matches the TARA / Motion Transfer v2 recipe. Note strength 0 does not disable temporal RoPE alignment in TARA; turn TARA off instead."),
                io.Float.Input("tara_window_seconds", default=h3_motion_ext.TARA_DEFAULTS["window_seconds"], min=0.0, max=10.0, step=0.01,
                    tooltip="TARA temporal alignment window in seconds (0.2 matches the Motion Transfer v2 recipe)."),
                io.Float.Input("tara_falloff_seconds", default=h3_motion_ext.TARA_DEFAULTS["falloff_seconds"], min=0.01, max=10.0, step=0.01,
                    tooltip="TARA temporal bias falloff in seconds (0.25 matches the Motion Transfer v2 recipe)."),
                io.Float.Input("tara_max_penalty", default=h3_motion_ext.TARA_DEFAULTS["max_penalty"], min=0.0, max=30.0, step=0.1,
                    tooltip="TARA maximum temporal penalty (10.0 is the Motion Transfer v2 workflow value; the TARA node default is 6.0). 0 disables the bias penalty."),
                io.Float.Input("tara_reference_mass", default=h3_motion_ext.TARA_DEFAULTS["reference_mass"], min=0.05, max=4.0, step=0.05,
                    tooltip="TARA redistribute-only attention mass for the motion video, relative to native H3 (0.8 is the Motion Transfer v2 workflow value; the TARA node default is 1.0). Lower follows prompt/LoRA more, copies the guide less; timing still comes from the bias."),
                io.Combo.Input("tara_strength_scale", options=h3_motion_ext.TARA_STRENGTH_SCALES,
                    default=h3_motion_ext.TARA_DEFAULTS["strength_scale"],
                    tooltip="TARA strength scaling. fixed uses strength as given; auto lowers the bias for reference guides with more tokens than the training size (try auto for high-resolution guides ~0.4MP and up)."),
                io.Combo.Input("tara_bias_preset", options=h3_motion_ext.TARA_BIAS_PRESETS,
                    default=h3_motion_ext.TARA_DEFAULTS["bias_preset"],
                    tooltip="TARA where the temporal bias is applied. full = every block and step (training default); blocks 0-11 or sigma >= 0.90 are faster approximations."),
                io.Combo.Input("tara_attention_backend", options=h3_motion_ext.TARA_ATTENTION_BACKENDS,
                    default=h3_motion_ext.TARA_DEFAULTS["attention_backend"],
                    tooltip="TARA attention backend. auto picks the fastest verified kernel for this GPU; flex is the original reference implementation; flash partitions needs no compile."),
                # ---- Motion Context continuation engine (hidden; staged) -----
                io.Combo.Input("motion_context_preset", options=h3_motion_ext.MOTION_CONTEXT_PRESETS,
                    default=h3_motion_ext.MOTION_CONTEXT_PRESETS[0],
                    tooltip="Motion Context continuation preset. legacy keyframe pin is the existing behavior (default for compatibility). light guard / one-take / talking head select the optional PrefixStream-inspired continuation engine and fall back to legacy when unavailable."),
                io.Combo.Input("motion_context_audio_mode", options=h3_motion_ext.MOTION_CONTEXT_AUDIO_MODES,
                    default=h3_motion_ext.MOTION_CONTEXT_AUDIO_MODES[0],
                    tooltip="How Motion Context carries audio across the join. match video handover aligns the protected audio prefix to the video handover window; custom tail uses motion_context_audio_frames; off continues picture only."),
                io.Int.Input("motion_context_audio_feather_ticks", default=0, min=0, max=240,
                    tooltip="Audio feather at the continuation handover, in H3 audio ticks (0 = hard handover, matching PrefixStream's default). Only used by non-legacy Motion Context presets."),
                io.Float.Input("motion_context_video_denoise", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip="Video prefix denoise for the masked-AV continuation engine (0.0 = hard-frozen prefix, experimental values free a little detail). Legacy keyframe-pin ignores it."),
                io.Boolean.Input("motion_context_root_refresh", default=False,
                    tooltip="Reuse early sampling history from the scene root latent to limit cumulative drift across long continuation chains (PrefixStream-inspired; non-legacy presets)."),
                io.Boolean.Input("motion_context_rolling_anchor", default=False,
                    tooltip="Promote a new local scene anchor when the shot changes and settles (PrefixStream-inspired rolling scene anchor; non-legacy presets)."),
                io.Boolean.Input("motion_context_continuous_decode", default=True,
                    tooltip="Decode parent + new latent as one continuous AV chain so the VAE keeps causal state across the join (PrefixStream-inspired; falls back to separate decode when unavailable)."),
                # ---- LoRA Manager (hidden) -----------------------------------
                io.String.Input("lora_stack", multiline=True, default="[]",
                    tooltip='LoRA Manager stack as JSON: [{"name": "subdir/file.safetensors", "strength": 1.0, "enabled": true}, ...]. Rows apply in order on a cloned model; disabled rows are skipped. The optional Motion Transfer v2 row is separate (motion_transfer_lora) and runs first.'),
                # ---- reference-video size / fps (appended) -------------------
                io.String.Input("ref_video_scales", multiline=True, default="",
                    tooltip="OPTIONAL. Per-reference-video output-size policy, one line per video in sockets-then-files order: '-' = default core 768px-short-edge rule plus ref_video_megapixels cap; 'auto' or 'target' = match the actual generation canvas AREA (preserving the video aspect, clamped 0.25x-2x); or a linear multiplier 0.25-2.0 (e.g. 0.5 halves each axis = 4x fewer reference rows). Applied to the reference video canvas BEFORE VAE encoding; source files are untouched. Written by the VIDEO REF inspector."),
                io.Combo.Input("ref_video_fps_mode", options=REF_VIDEO_FPS_MODES,
                    default=REF_VIDEO_FPS_MODES[0],
                    tooltip="How file-picked reference videos are converted to H3's 24 fps (clip length is preserved). nearest 24 fps (drop/duplicate): default, picks the nearest source frame per 24fps slot - frame-skip above 24fps, duplicate below. blend to 24 fps: temporally blends the two neighbouring source frames instead (smoother motion, slight blur). Socket videos are used as wired."),
                # ---- per-track prompts / guide audio (appended) --------------
                io.String.Input("v2v_prompt", multiline=True, default="",
                    tooltip="Prompt for V2V RESTYLE mode only (used when a V2V source is active). It becomes the primary prompt; Global Prompt is appended after it as extra shared direction. Ignored in Motion Transfer mode (V2V and Motion Transfer are mutually exclusive)."),
                io.String.Input("motion_transfer_prompt", multiline=True, default="",
                    tooltip="Prompt for MOTION TRANSFER mode only (used when no V2V source is active; ignored under V2V). It becomes the primary prompt; Global Prompt is appended after it. Deterministic subject/guide buttons and the motion_transfer: template/lint edit this field."),
                io.Boolean.Input("ref_video_mute", default=False,
                    tooltip="Motion Transfer / guide video audio: ON strips embedded soundtracks from reference videos (and ignores ref_video_audio sockets), so the guide voice/music never conditions the render. OFF keeps audio as before. Ignored while V2V is active (video refs are inactive in V2V mode)."),
                # ---- Seamless loop (appended; circular time, internal render only) ----
                # optional=True keeps them in ComfyUI's optional input group, so
                # every existing required/socket/optional slot index is unchanged.
                io.Boolean.Input("seamless_loop", optional=True, default=False,
                    tooltip="Seamless loop (circular time): close H3's rotary time axis into a ring so one render loops with no start or end - picture and sound. The input length stays 17n+5; the loop output is 17n (5 frames shorter; e.g. 124 -> 119). Internal render only; requires at least 56 input frames (51-frame loop). No last frame, V2V, Motion Context, TARA, sound anchors, a Speed Curve (motion_scale / motion_curve), timed-text RoPE modes or finishing passes in loop mode. Timed references follow the ring with loop_references ('in step' or 'free')."),
                io.Int.Input("loop_plays", optional=True, default=1, min=1, max=16,
                    tooltip="How many times the seamless loop repeats in the delivered frames/audio. 1 = one lap; 2+ repeats inside the same output with no gap in picture or sound."),
                io.Combo.Input("loop_references", optional=True, options=["in step", "free"], default="in step",
                    tooltip="Timed reference videos/audio in seamless loop mode. 'in step' keeps each reference moment tied to the same loop moment (first lap follows the loop ring); 'free' leaves references fixed so they lend only look or voice, not timing."),
                # ---- Anime Cadence camera / bounds (appended) ---------------
                # Append-only: widgets_values is positional. hold = original
                # whole-frame hold; smooth/follow need OpenCV and gracefully
                # fall back to hold when it is unavailable.
                io.Combo.Input("cadence_camera", optional=True, options=["hold", "smooth", "follow"], default="hold",
                    tooltip="AnimeCadence camera handling while the camera moves. hold (default): hold the whole frame, camera steps on 2s/3s. smooth: leave moving-camera frames on real 1s frames and hold only where the camera is still. follow: hold the drawing but pan it along a pure 2D camera move every frame, falling back to real 1s on 3D zooms / push-ins / strong parallax or unsure spans. smooth/follow need OpenCV (cv2); without it they fall back to hold. Follow planning uses camera-compensated motion in auto modes. Internal render only."),
                io.Int.Input("cadence_min_hold", optional=True, default=2, min=1, max=8,
                    tooltip="AnimeCadence adaptive mode: minimum frames before a new drawing can start (default 2)."),
                io.Int.Input("cadence_max_hold", optional=True, default=4, min=1, max=24,
                    tooltip="AnimeCadence adaptive mode: maximum frames a drawing may be held before a new one starts (default 4)."),
                io.Int.Input("cadence_offset", optional=True, default=0, min=0, max=3,
                    tooltip="AnimeCadence fixed modes (twos/threes/fours): starting phase offset in frames (default 0 = first drawing starts at frame 0)."),
                # ---- Fast De-Rope splice options (appended) ----------------
                io.Boolean.Input("derope_match_exposure", optional=True, default=True,
                    tooltip="Fast De-Rope: match the redraw's exposure/colour to pass 1 with one gain per shot and colour channel (median ratio clamped 0.85-1.2), so a redrawn burst does not come back darker/brighter or flicker. On by default."),
                io.Float.Input("derope_restore_static", optional=True, default=0.03, min=0.0, max=1.0, step=0.005,
                    tooltip="Fast De-Rope static lock: keep pass-1 pixels in regions that stay still across a whole shot (grey change below this threshold per 16 px cell, default 0.03; 0 = redraw the whole frame inside a burst). Prevents static backgrounds from boiling in the redraw and preserves pass-1 detail."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(),
                     io.Float.Output(display_name="v2v_denoise",
                                     tooltip="The restyle amount -- wire to H3 Basic Scheduler's denoise socket so the editor drives it. Forced to 1.0 when no v2v source is set (an empty latent must denoise in full), so one graph handles both generation and restyling."),
                     io.Image.Output(display_name="frames",
                                     tooltip="H3-TED: the decoded, fully processed clip. Only produced when model + sampler + sigmas + noise are all connected; otherwise empty."),
                     io.Audio.Output(display_name="audio",
                                     tooltip="H3-TED: the decoded soundtrack. Needs audio_vae; otherwise empty."),
                     io.Model.Output(display_name="model",
                                     tooltip="H3-TED: MODEL passthrough with the LoRA Manager stack and optional TARA-H3 applied, for external sampler/guider wiring. Returns the original model untouched when no stack row or TARA is active; None when no model input is connected.")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        """Re-execute when a file-sourced image changes on disk.

        Filenames alone are part of the normal input comparison; this adds
        mtime+size so overwriting a file in the input folder invalidates the cache
        (full-content hashing would be slow for several multi-MB stills).
        """
        names = [f.strip() for f in (kwargs.get("first_frame_file", ""),
                                     kwargs.get("last_frame_file", "")) if f and f.strip()]
        for field in ("middle_frame_files", "ref_image_files", "ref_audio_files",
                      "ref_video_files"):
            names += file_lines(kwargs.get(field, ""))
        if (kwargs.get("v2v_video_file") or "").strip():
            names.append(kwargs["v2v_video_file"].strip())
        if (kwargs.get("motion_context_file") or "").strip():
            names.append(kwargs["motion_context_file"].strip())
        # sound anchors name their files inside the spec, one per line
        try:
            names += [e["file"] for e in
                      parse_sound_anchors(kwargs.get("sound_anchors", "") or "", 2)]
        except ValueError:
            pass   # a malformed spec is reported at execute, not here
        parts = []
        for n in names:
            try:
                st = os.stat(folder_paths.get_annotated_filepath(n))
                parts.append("%s:%d:%d" % (n, st.st_mtime_ns, st.st_size))
            except OSError:
                parts.append(n + ":missing")
        return ";".join(parts)

    @staticmethod
    def _append_frame_notes(prompt, spec, has_first):
        """Append '<Picture N> at N.Ns: description' notes for described waypoints.

        Picture numbering must match the tokenizer's, which labels images 1-based in
        the order they are handed over -- so it is the waypoint's position among the
        images, not its spec line, that decides the label.
        """
        if not any(e["text"] for e in spec):
            return prompt
        base = 2 if has_first else 1  # waypoints follow first_frame in the image list
        notes = []
        for offset, entry in enumerate(sorted(spec, key=lambda e: e["index"])):
            if not entry["text"]:
                continue
            notes.append("<Picture %d> at %.1f seconds: %s." % (
                base + offset, entry["index"] / float(FPS_HINT), entry["text"].rstrip(".")))
        joined = " ".join(notes)
        return "%s %s" % (prompt.rstrip(), joined) if prompt.strip() else joined

    @staticmethod
    def _compose_timed_text(prompt, beats, mode):
        """Append beat prose and return (prompt, [(prefix_before, prefix_after), ...]).

        The prefix pairs let beat_spans() measure each beat's token range cumulatively.
        In 'rope only' the time words are dropped, so only the description itself is
        relocated -- the position has to carry the timing on its own.
        """
        spans = []
        out = prompt.rstrip()
        for beat in beats:
            if mode == "rope only":
                fragment = beat["text"].rstrip(".") + "."
            else:
                fragment = "At %.1f seconds: %s." % (
                    beat["index"] / float(FPS_HINT), beat["text"].rstrip("."))
            before = out
            out = ("%s %s" % (out, fragment)).strip() if out else fragment
            spans.append((before, out))
        return out, spans

    @classmethod
    def execute(cls, clip, vae, prompt, width, height, length,
                first_frame_strength=1.0, last_frame_strength=1.0, middle_frame_spec="",
                timed_text="", timed_text_mode="text only",
                ref_spec="", ref_image_size="match", ref_megapixels=0.0,
                ref_audio_strength=1.0, mask_ref_pixels=False,
                first_frame_file="", last_frame_file="", middle_frame_files="",
                ref_image_files="", ref_audio_files="",
                ref_video_spec="", ref_video_files="", ref_video_megapixels=0.0,
                ref_video_crops="",
                v2v_video_file="", v2v_start_seconds=0.0, v2v_end_seconds=0.0,
                v2v_crop="", v2v_denoise=0.55,
                motion_context_file="", motion_context_end_seconds=0.0,
                motion_context_frames=22, motion_context_audio_frames=22,
                v2v_noise=0.0, v2v_noise_declare=1.0,
                motion_context_reuse_latent=True,
                motion_context_anchor_brightness=True, motion_context_strength=0.92,
                first_frame_crop="", last_frame_crop="",
                middle_frame_crops="", ref_image_crops="",
                motion_scale=1.0, motion_curve="", sound_anchors="",
                first_frame=None, last_frame=None, middle_frames=None,
                ref_images=None, ref_masks=None, ref_audios=None,
                ref_videos=None, ref_video_audios=None,
                v2v_images=None, v2v_audio=None,
                audio_vae=None,
                # H3-TED additions
                model=None, sampler=None, sigmas=None, noise=None,
                anime_cadence=False, cadence_mode="twos", cadence_pick="sharpest",
                cadence_sensitivity=1.0,
                relay_hires=False, hires_scale=1.5, hires_sigma=0.6, hires_steps=2,
                res_cascade=False, cascade_split=0.5, cascade_scale=1.5,
                fast_derope=False, derope_threshold=0.09, derope_sigma=0.45,
                derope_steps=4, derope_feather=3, res_multiplier=1.0,
                context_windows=False, context_length=124, context_overlap=39,
                context_fuse_method="pyramid", context_freenoise=True,
                context_split_conds=False, context_sequential_steps=0,
                context_carry_frames=5,
                desmear_enabled=False, desmear_model="none",
                desmear_motion_mode="auto adaptive 4x (1x/2x/3x/4x)",
                desmear_steps=2, desmear_sharpen=0.0,
                # V2V & Motion Transfer / optional TARA + LoRA (appended)
                motion_transfer_mode="off", motion_video_index=1, ref_video_ranges="",
                motion_transfer_lora=False, motion_transfer_lora_name="",
                motion_transfer_lora_strength=1.0,
                tara_reference_mode=None, tara_strength=None,
                tara_window_seconds=None, tara_falloff_seconds=None,
                tara_max_penalty=None, tara_reference_mass=None,
                tara_strength_scale=None, tara_bias_preset=None,
                tara_attention_backend=None,
                # Motion Context continuation engine options (stored; staged)
                motion_context_preset="legacy keyframe pin",
                motion_context_audio_mode="match video handover",
                motion_context_audio_feather_ticks=0,
                motion_context_video_denoise=0.0,
                motion_context_root_refresh=False,
                motion_context_rolling_anchor=False,
                motion_context_continuous_decode=True,
                # LoRA Manager stack (JSON)
                lora_stack="[]",
                # Reference-video size / fps policy (appended)
                ref_video_scales="", ref_video_fps_mode=REF_VIDEO_FPS_MODES[0],
                # Per-track prompts / guide audio mute (appended)
                v2v_prompt="", motion_transfer_prompt="", ref_video_mute=False,
                # Seamless loop (appended)
                seamless_loop=False, loop_plays=1, loop_references="in step",
                # Anime Cadence camera / bounds (appended)
                cadence_camera="hold", cadence_min_hold=2,
                cadence_max_hold=4, cadence_offset=0,
                # Fast De-Rope splice options (appended)
                derope_match_exposure=True,
                derope_restore_static=0.03) -> io.NodeOutput:
        # Res multiplier: the widgets stay the composition's BASE size (that is
        # what the editor shows and remembers); the canvas actually generated is
        # base x multiplier on the model's 32px grid. Applied FIRST so the v2v
        # framing path, keyframe cover-crops, ref 'match' sizing and the latent
        # all agree on one canvas.
        try:
            _rm = float(res_multiplier)
        except (TypeError, ValueError):
            _rm = 1.0
        if abs(_rm - 1.0) > 1e-6:
            _rm = min(5.0, max(0.1, _rm))
            _rw = min(nodes.MAX_RESOLUTION,
                      max(32, int(round(width * _rm / 32.0)) * 32))
            _rh = min(nodes.MAX_RESOLUTION,
                      max(32, int(round(height * _rm / 32.0)) * 32))
            logging.info("H3-TED: res multiplier %.2fx: %dx%d -> %dx%d.",
                         _rm, width, height, _rw, _rh)
            width, height = _rw, _rh
        # ---- Seamless loop (circular time): validate before any footage loads --
        loop_on = bool(seamless_loop)
        loop_refs = str(loop_references or "in step")
        if loop_refs not in ("in step", "free"):
            raise ValueError("H3-TED: loop_references must be 'in step' or 'free', got %r."
                             % (loop_references,))
        try:
            loop_plays = max(1, min(16, int(loop_plays)))
        except (TypeError, ValueError):
            loop_plays = 1
        if loop_on:
            if (v2v_images is not None or v2v_audio is not None
                    or str(v2v_video_file or "").strip()):
                raise ValueError(
                    "H3-TED: seamless_loop is not available with a V2V source -- "
                    "clear V2V or turn seamless loop off.")
            if str(motion_context_file or "").strip():
                raise ValueError(
                    "H3-TED: seamless_loop is not available with Motion Context -- "
                    "clear the motion-context clip or turn seamless loop off.")
            if last_frame is not None or str(last_frame_file or "").strip():
                raise ValueError(
                    "H3-TED: a seamless loop has no last frame -- clear last_frame "
                    "(socket and file) or turn seamless loop off.")
            if str(motion_transfer_mode or "off") in ("tara", "native + tara"):
                raise ValueError(
                    "H3-TED: seamless_loop does not support TARA-H3 (TARA assumes a "
                    "linear timeline) -- use Motion Transfer mode 'native' (optionally "
                    "with MT v2 LoRA) or turn seamless loop off.")
            if str(sound_anchors or "").strip():
                raise ValueError(
                    "H3-TED: sound_anchors is not available with seamless_loop -- "
                    "clear sound anchors or turn seamless loop off.")
            try:
                _ms = float(motion_scale)
            except (TypeError, ValueError):
                _ms = 1.0
            if abs(_ms - 1.0) > 1e-6 or str(motion_curve or "").strip():
                raise ValueError(
                    "H3-TED: the Speed Curve (motion_scale / motion_curve) is not "
                    "available with seamless_loop -- clear the Speed Curve (set "
                    "motion_scale to 1.0 and clear motion_curve), or turn seamless "
                    "loop off.")
            if str(timed_text or "").strip() and str(timed_text_mode or "text only") != "text only":
                raise ValueError(
                    "H3-TED: seamless_loop needs timed_text_mode 'text only' when "
                    "timed text is set (rope modes assume a linear timeline).")
            _wire_names = ("model", "sampler", "sigmas", "noise")
            _wire_vals = (model, sampler, sigmas, noise)
            _missing_wire = [n for n, v in zip(_wire_names, _wire_vals) if v is None]
            if _missing_wire:
                raise ValueError(
                    "H3-TED: seamless_loop needs the internal render path: connect ALL "
                    "of model, sampler, sigmas and noise (missing: %s)."
                    % ", ".join(_missing_wire))
            _ignored = []
            for _name, _val in (("anime_cadence", anime_cadence),
                                ("relay_hires", relay_hires),
                                ("res_cascade", res_cascade),
                                ("fast_derope", fast_derope),
                                ("desmear_enabled", desmear_enabled),
                                ("context_windows", context_windows)):
                if _val:
                    _ignored.append(_name)
            if _ignored:
                logging.warning(
                    "H3-TED: seamless_loop ignores unsupported finishing pass(es): %s.",
                    ", ".join(_ignored))
            anime_cadence = relay_hires = res_cascade = fast_derope = \
                desmear_enabled = context_windows = False
        # v2v: when source footage is given, the LATENT output becomes that
        # footage encoded for partial denoise, and the clip length follows it.
        # All conditioning (keyframes, refs, beats) still applies on top.
        v2v_frames, v2v_snd = None, None
        if v2v_images is not None:
            v2v_frames, v2v_snd = v2v_images, v2v_audio
        elif v2v_video_file.strip():
            # no 15s cap here: the section is cut in SOURCE time below, so the
            # scrubbed in/out points must be reachable anywhere in the file
            v2v_frames, v2v_snd = load_input_video(v2v_video_file.strip(), "v2v_video_file",
                                                   max_seconds=None)
            if v2v_audio is not None:
                v2v_snd = v2v_audio
        elif v2v_audio is not None:
            raise ValueError("H3-TED: v2v_audio is connected but there is no v2v "
                             "source (connect v2v_images or set v2v_video_file).")
        if v2v_frames is not None:
            total = v2v_frames.shape[0]
            s = max(0, min(total, int(round(v2v_start_seconds * FPS_HINT))))
            e = total if v2v_end_seconds <= 0 else max(0, min(total, int(round(v2v_end_seconds * FPS_HINT))))
            if v2v_end_seconds > 0 and v2v_end_seconds * FPS_HINT > total:
                logging.info("H3-TED: v2v section end %.1fs is past the %.1fs source "
                             "-- clamped to the end.", v2v_end_seconds, total / FPS_HINT)
            if e <= s:
                raise ValueError("H3-TED: empty v2v section -- start %.2fs to end "
                                 "%s of a %.2fs source."
                                 % (v2v_start_seconds,
                                    "the end (0)" if v2v_end_seconds <= 0
                                    else "%.2fs" % v2v_end_seconds,
                                    total / FPS_HINT))
            frames_sel = v2v_frames[s:e]
            snd_sel = v2v_snd
            if snd_sel is not None and snd_sel.get("waveform") is not None:
                sr = snd_sel["sample_rate"]
                a0, a1 = int(round(s / FPS_HINT * sr)), int(round(e / FPS_HINT * sr))
                sl = snd_sel["waveform"][..., a0:a1]
                if sl.shape[-1] < a1 - a0:
                    pad = torch.zeros(*sl.shape[:-1], (a1 - a0) - sl.shape[-1],
                                      dtype=sl.dtype, device=sl.device)
                    sl = torch.cat([sl, pad], dim=-1)
                snd_sel = {"waveform": sl, "sample_rate": sr}
            vc = parse_crop_spec(v2v_crop, 1, "v2v_crop")[0]
            if vc is not None:
                # framed v2v: the window is locked to the WIDGET canvas aspect and
                # resized to exactly that canvas -- width/height mean something
                # again (unframed v2v below lets the footage define the canvas).
                # Snap the widgets to the 32 grid FIRST: build_v2v_latent re-rounds
                # anyway, and resizing to unsnapped dims would mean a second
                # resample plus a canvas that silently differs from the promise.
                cw = max(32, int(round(width / 32)) * 32)
                ch = max(32, int(round(height / 32)) * 32)
                if (cw, ch) != (width, height):
                    logging.info("H3-TED: v2v framing canvas snapped to the 32 grid: "
                                 "%dx%d -> %dx%d.", width, height, cw, ch)
                frames_sel = apply_crop(frames_sel, vc, cw, ch)
                frames_sel = _resize(frames_sel, cw, ch, "disabled")
            from .h3_v2v import build_v2v_latent
            latent, frame_count = build_v2v_latent(vae, audio_vae, frames_sel, snd_sel,
                                                   FPS_HINT, 0.0, "v2v source")
            # the footage defines the canvas: keyframes, crop windows and 'match'
            # ref sizing must all conform to IT, or their spatial rope grids
            # misalign with the video rows they anchor to
            vshape = latent["samples"].tensors[0].shape
            fw, fh = vshape[-1] * 16, vshape[-2] * 16
            if (fw, fh) != (width, height):
                logging.info("H3-TED: v2v canvas follows the footage: %dx%d "
                             "(width/height widgets %dx%d ignored).", fw, fh, width, height)
            width, height = fw, fh
            trained_area = 768 * 1344
            if width * height > trained_area * 1.1:
                logging.warning("H3-TED: v2v canvas %dx%d is %.1fx the trained "
                                "~768x1344 area -- steps will be slow and quality may "
                                "drift. Frame the footage (v2v ⛶) to a smaller canvas, "
                                "or downscale the source first.",
                                width, height, width * height / trained_area)
            logging.info("H3-TED: v2v source active -- clip length follows the "
                         "footage (%d frames, %.1fs); the length widget is ignored. "
                         "Sample at denoise 0.3-0.7 to restyle.",
                         frame_count, frame_count / FPS_HINT)
            # Structure scramble: blend the footage latent toward noise BEFORE
            # the sampler sees it. Raising denoise alone can't reliably break
            # the source, because the footage is correlated along the time axis
            # while the sampler's noise is i.i.d. per frame -- the model
            # integrates the structure back out. Destroying it here is the one
            # thing sampling cannot undo.
            b = max(0.0, min(1.0, float(v2v_noise)))
            if b > 0.0:
                parts = list(latent["samples"].unbind())
                parts = [flow_blend(p, 1.0 - b, V2V_NOISE_SEED + i)
                         for i, p in enumerate(parts)]
                latent = {"samples": comfy.nested_tensor.NestedTensor(tuple(parts))}
                logging.info("H3-TED: v2v latent scrambled %.0f%% toward noise "
                             "(%.0f%% of the footage structure left).", b * 100,
                             (1.0 - b) * 100)
        else:
            latent, frame_count = _empty_av_latent(width, height, length)
            if loop_on:
                from . import h3_loop
                latent, _loop_chunks = h3_loop.trim_loop_latent(latent)
                _loop_frames = _loop_chunks * h3_loop.CHUNK_FRAMES
                logging.info(
                    "H3-TED: seamless_loop -- %d input frames -> %d-frame loop "
                    "(%.2fs), %d chunk(s), references=%s, plays=%d.",
                    frame_count, _loop_frames, _loop_frames / float(FPS_HINT),
                    _loop_chunks, loop_refs, loop_plays)
                frame_count = _loop_frames

        # V2V and Motion Transfer are mutually exclusive in the editor:
        #   * V2V active  -> V2V primary prompt; Motion Transfer mode, MT LoRA,
        #                    TARA and reference videos are inactive.
        #   * V2V inactive -> Motion Transfer primary prompt if filled.
        # Global Prompt is appended after the active track prompt as shared
        # extra direction.
        v2v_active = v2v_frames is not None
        prompt, _prompt_track, _prompt_global = h3_motion_ext.compose_track_prompt(
            prompt, v2v_prompt, motion_transfer_prompt, v2v_active)
        if _prompt_track:
            logging.info("H3-TED: using %s prompt%s.", _prompt_track,
                         " + Global Prompt" if _prompt_global else "")
        _mt_mode_requested = str(motion_transfer_mode or "off")
        if v2v_active and _mt_mode_requested != "off":
            logging.warning(
                "H3-TED: V2V source is active -- Motion Transfer mode %r is "
                "inactive (V2V and Motion Transfer are mutually exclusive; clear V2V "
                "to use Motion Transfer).", _mt_mode_requested)
        effective_mt_mode = "off" if v2v_active else motion_transfer_mode

        # Autogrow hands back a name->value dict; order by slot number, drop empties.
        # Slots are kept because masks pair with their SAME-NUMBERED image, not with
        # its position among the connected ones -- ref_mask_2 belongs to ref_image_2
        # even when ref_image_0 and ref_image_1 are empty.
        def slot_items(grow):
            return [(int(k.rsplit("_", 1)[-1]), grow[k])
                    for k in sorted((grow or {}).keys(),
                                    key=lambda n: int(n.rsplit("_", 1)[-1]))
                    if grow[k] is not None]

        def in_slot_order(grow):
            return [v for _, v in slot_items(grow)]

        # sockets first (slot order), then file-picked images -- the ordering every
        # spec field pairs with. Sockets win over their file fields for first/last.
        if first_frame is None and first_frame_file.strip():
            first_frame = load_input_image(first_frame_file.strip(), "first_frame_file")
        if last_frame is None and last_frame_file.strip():
            last_frame = load_input_image(last_frame_file.strip(), "last_frame_file")

        # user-chosen framing: keyframe windows are locked to the generation aspect,
        # so the cover-crop resizes below become distortion-free by construction
        if first_frame is not None:
            first_frame = apply_crop(first_frame,
                                     parse_crop_spec(first_frame_crop, 1, "first_frame_crop")[0],
                                     width, height)
        if last_frame is not None:
            last_frame = apply_crop(last_frame,
                                    parse_crop_spec(last_frame_crop, 1, "last_frame_crop")[0],
                                    width, height)

        mids = in_slot_order(middle_frames)
        mids += [load_input_image(fn, "middle_frame_files") for fn in file_lines(middle_frame_files)]
        mids = [apply_crop(img, c, width, height)
                for img, c in zip(mids, parse_crop_spec(middle_frame_crops, len(mids),
                                                        "middle_frame_crops"))]

        ref_slots = slot_items(ref_images)
        ref_slots += [(None, load_input_image(fn, "ref_image_files"))
                      for fn in file_lines(ref_image_files)]
        refs = [img for _, img in ref_slots]
        ref_mask_by_slot = dict(slot_items(ref_masks))
        stray = sorted(set(ref_mask_by_slot) - {s for s, _ in ref_slots if s is not None})
        if stray:
            raise ValueError(
                "H3-TED: ref_mask_%s has no matching ref_image_%s. Masks pair "
                "with the same-numbered reference image."
                % (stray[0], stray[0]))
        ref_strengths = parse_ref_spec(ref_spec, len(refs))
        spec = parse_middle_spec(middle_frame_spec, len(mids), frame_count)
        if spec and not middle_frame_patch.install():
            raise RuntimeError("H3-TED: middle keyframes need the PackedLayout "
                               "extension, which could not be installed. See the log.")

        # -- motion context: pin the previous clip's tail at this clip's head --
        # One VAE call on a grid-snapped run of tail frames; each latent step of
        # the encoded run becomes a full-strength keyframe at its exact pixel
        # offset (the exclusive cumsum of the (1,4,4,4,4) token pattern), so the
        # motion between the frames lives INSIDE the pinned latents. Context
        # rows are ground truth -- strength 1.0, no noise_aug, untouched by the
        # sub-1.0 label machinery.
        mc_file = (motion_context_file or "").strip()
        mc_keyframes, mc_span = [], 0
        mc_audio_kf, mc_audio_ref = None, None
        if motion_context_reuse_latent:
            # Arm on EVERY render, not just ones that are already continuing.
            # A chain's first link continues a clip that was rendered before any
            # motion context existed, so arming only when mc_file is set captures
            # nothing in time and link 1 always falls back to decoding the mp4 and
            # re-encoding it -- the round trip this cache exists to remove, taken
            # exactly where the join is most visible. Costs one CPU copy of the
            # tail per render (a few MB, see KEEP_VIDEO_STEPS).
            if h3_latent_cache.install():
                h3_latent_cache.arm()
        if mc_file:
            if not middle_frame_patch.install():
                raise RuntimeError(
                    "H3-TED: motion context needs the PackedLayout extension, "
                    "which could not be installed. See the log. Plain ⏭ continuation "
                    "(final frame -> first frame) still works.")
            if v2v_frames is not None:
                logging.warning(
                    "H3-TED: motion context AND a v2v source are both set -- the "
                    "pinned head frames will fight the footage being restyled over the "
                    "same opening. This combination is untested; expect odd joins.")
            mc_frames, mc_snd = load_input_video(mc_file, "motion_context_file",
                                                 max_seconds=None)
            total_mc = mc_frames.shape[0]
            cut = total_mc
            if motion_context_end_seconds > 0:
                cut = max(1, min(total_mc,
                                 int(round(motion_context_end_seconds * FPS_HINT))))
                if cut < total_mc:
                    logging.info("H3-TED: motion context continues from %.2fs "
                                 "(frame %d of %d) of %r.",
                                 motion_context_end_seconds, cut, total_mc, mc_file)
            n = max(1, min(int(motion_context_frames), cut))
            run = next(g for g in MC_VIDEO_RUN_GRID if g <= n)
            if run != n:
                logging.info("H3-TED: motion context %d frames is off the video "
                             "VAE's run grid -- pinning the last %d instead (usable "
                             "runs: 1, 5, 22, 39).", n, run)
            if run >= frame_count:
                raise ValueError(
                    "H3-TED: motion context of %d frames into a %d-frame clip "
                    "-- the pinned run must be a small fraction of the timeline. "
                    "Lengthen the clip or lower motion_context_frames." % (run, frame_count))
            # Is the run we are about to pin actually moving? A frozen tail
            # pinned at the head makes the next clip open frozen, and the link
            # after that pins THAT. We only warn: silently moving the cut here
            # would disagree with the reel, which still holds the full clip, and
            # you would see the freeze play and then jump backwards. The editor
            # scans on add-to-reel and moves the card's out-trim instead, so the
            # export and the handover follow one number. See h3_freeze.
            try:
                fz = h3_freeze.analyse(mc_frames[max(0, cut - run):cut])
                if fz["frozen"]:
                    at = max(0, cut - run) + fz["freeze_start"]
                    logging.warning(
                        "H3-TED: the %d frames being pinned are frozen from "
                        "frame %d (%.2fs) -- %s. The next clip will open on a "
                        "still. Trim %r back to about %.2fs and continue from "
                        "there (the editor's reel does this for you).",
                        run, at, at / FPS_HINT, h3_freeze.describe(fz),
                        mc_file, at / FPS_HINT)
            except Exception:
                logging.debug("H3-TED: freeze scan skipped", exc_info=True)
            # Safe tail bridge: stop PINNING a couple of frames before the
            # previous clip stops PLAYING, so its own real frames cover the
            # unstable opening of this one. See MC_BRIDGE_FRAMES.
            bridge = max(0, min(int(MC_BRIDGE_FRAMES), cut - run))
            pin_cut = cut - bridge
            # Best case: this clip is the render we just made and its latent is
            # still in the session cache -- pin THAT instead of decoding the
            # file and re-encoding it. Skips a full VAE round trip per link,
            # which is the loss that compounds down a chain.
            mc_cached = None
            if motion_context_reuse_latent:
                h3_latent_cache.install()
                entry, why = h3_latent_cache.matches(mc_file, width, height)
                if entry is not None:
                    got = mc_slice_from_latent(entry, run, pin_cut)
                    if got is None:
                        logging.info("H3-TED: cached latent can't serve a "
                                     "%d-frame run ending at frame %d — re-encoding.",
                                     run, pin_cut)
                    else:
                        mc_cached = (entry, got)
                else:
                    logging.info("H3-TED: motion context re-encoding (%s).", why)
            else:
                # never silent: a disabled toggle used to look identical to a
                # working cache in the log, which hid a whole VAE round trip
                logging.warning(
                    "H3-TED: motion_context_reuse_latent is OFF — this link "
                    "decodes the clip and re-encodes it through the VAE. That round "
                    "trip is what prints the 16px grid into a chain; switch it on "
                    "unless you have a reason not to.")

            if mc_cached is not None:
                entry, (blocks, offsets, span, head_start, head_end) = mc_cached
                dev = comfy.model_management.intermediate_device()
                mc_keyframes = [{"resolved_frame_index": offsets[k],
                                 "latent": blocks[k].to(dev)}
                                for k in range(len(blocks))]
                mc_span = span
                logging.info("H3-TED: motion context taken straight from "
                             "the cached latent — no VAE round trip this link "
                             "(%d steps, %d frames).", len(blocks), span)
                if span > run:
                    # not a fault: the run was extended back to a phase-0
                    # boundary so its latent steps tile time the same way the
                    # target's do. Say so, because the delivered clip is that
                    # much shorter and the reason is not otherwise visible.
                    logging.info(
                        "H3-TED: the pinned run was extended from %d to %d "
                        "frames to start on a latent-step boundary — mid-clip "
                        "handovers rarely land on one. The extra %.2fs is head "
                        "that gets trimmed, not lost content.",
                        run, span, (span - run) / FPS_HINT)
            else:
                # snap BEFORE slicing: encoding an off-grid count would make the VAE
                # keep the FIRST covered frames of the slice, ending the pinned run
                # early and shifting the join by the difference
                tail = _resize(mc_frames[pin_cut - run:pin_cut], width, height,
                               "disabled")
                enc = vae.encode(tail)
                steps = int(enc.shape[2])
                if mc_pixel_frames(steps) != run:
                    raise RuntimeError(
                        "H3-TED: %d context frames encoded to %d latent steps "
                        "covering %d -- the video VAE's downscale grid changed upstream. "
                        "Refusing to render a shifted join." % (run, steps, mc_pixel_frames(steps)))
                offsets = mc_step_offsets(steps)
                mc_keyframes = [{"resolved_frame_index": offsets[k],
                                 "latent": enc[:, :, k:k + 1]} for k in range(steps)]
                mc_span = run
                # a fresh encode always starts on phase 0 and ends at the pin
                head_start, head_end = pin_cut - run, pin_cut - 1

            # BRIGHTNESS ANCHORING (optional), measured off the RENDERED PIXELS.
            #
            # The pinned context is what the model matches, so correcting IT
            # keeps a chain level -- no gain on finished pixels, no VAE, and no
            # assumption about how much any given link drifts. Closed loop:
            # measure what the previous render actually came out at, push the
            # error into the context we hand over. A partly-followed nudge means
            # a slightly larger correction next link, so it converges.
            #
            # Measured in PIXELS, off the file we already decoded for the freeze
            # scan. It used to read the cached latent through comfy's preview
            # map, which had two problems: a cache miss (any re-roll) left it
            # undefined so the whole feature silently did nothing, and the map is
            # a linear approximation whose absolute value is not a brightness at
            # all -- only differences through it mean anything.
            #
            # NOT a calibration of the latent against its own pixels. That looks
            # tempting and is wrong: the pinned latent already decodes to the
            # source, so any gap between its predicted and true level IS the
            # map's error, and "correcting" it would double that error rather
            # than remove it. Both terms here are pixel measurements, so the
            # map's offset cancels and only its slope is trusted -- which is what
            # `unit` is solved for.
            #
            # Regional, because the drift that actually shows is: a sky that
            # steps while the road does not moves the frame mean barely at all.
            if motion_context_anchor_brightness and mc_keyframes:
                win = mc_frames[head_start:head_end + 1]
                lvl = h3_latent_cache.frame_luma(win)
                lat = mc_keyframes[0]["latent"]
                grid = h3_latent_cache.frame_luma_grid(
                    win, int(lat.shape[-2]), int(lat.shape[-1]))
                a = h3_latent_cache.anchor_get()
                ag = h3_latent_cache.anchor_grid_get()
                if lvl is None:
                    pass
                elif a is None:
                    h3_latent_cache.anchor_set(lvl, "first link of this chain",
                                               grid)
                else:
                    lim = float(MC_ANCHOR_CLAMP)
                    err = a - lvl
                    shift = max(-lim, min(lim, err))
                    dmap = None
                    if ag is not None and grid is not None and ag.shape == grid.shape:
                        dmap = (ag - grid).clamp(-lim, lim)
                    if abs(err) > lim:
                        logging.info("H3-TED: brightness error %.4f exceeds "
                                     "the +-%.2f clamp — correcting what's safe; "
                                     "a real lighting change re-anchors when you "
                                     "clear the reel.", err, lim)
                    if dmap is not None and float(dmap.abs().max()) > 1e-4:
                        for kf in mc_keyframes:
                            kf["latent"] = h3_latent_cache.shift_latent_luma_grid(
                                kf["latent"], dmap)
                        logging.info(
                            "H3-TED: brightness anchor — the previous render "
                            "sat at %.4f vs anchor %.4f; pinned context nudged "
                            "%+.4f mean, %+.4f..%+.4f across regions (measured "
                            "in pixels).", lvl, a, shift,
                            float(dmap.min()), float(dmap.max()))
                    elif abs(shift) > 1e-4:
                        for kf in mc_keyframes:
                            kf["latent"] = h3_latent_cache.shift_latent_luma(
                                kf["latent"], shift)
                        logging.info(
                            "H3-TED: brightness anchor — the previous render "
                            "sat at %.4f vs anchor %.4f, nudging the pinned "
                            "context %+.4f (measured in pixels).", lvl, a, shift)

            # Where the delivered clip starts: straight after the pinned head.
            # Its first frame is the unstable one; the reel corrects its level
            # rather than dropping it, so no time is lost and the model has seen
            # everything the previous clip shows.
            mc_head_trim = int(mc_span)
            if head_end + 1 < cut:
                # a handover that is not on a latent-step boundary leaves a few
                # frames the previous clip shows but the model never saw. Small,
                # but it is exactly how an object entering frame goes missing, so
                # say it rather than let it be a mystery.
                logging.info(
                    "H3-TED: the handover at frame %d is %d frame(s) past the "
                    "last latent-step boundary (%d). Those frames play in the "
                    "previous clip but are not pinned, so anything that appears "
                    "in them is new to this render. Trim the previous clip to "
                    "%.2fs to line the two up exactly.",
                    cut, cut - (head_end + 1), head_end + 1,
                    (head_end + 1) / FPS_HINT)
            # The editor works the head trim out from the widgets at QUEUE time,
            # but phase alignment and the bridge are only decidable here. Tell it,
            # or it trims the requested run and leaves repeated (and unstable)
            # frames at the start of the delivered clip.
            _announce_head(mc_span, mc_head_trim)

            # audio context: the tail waveform ending at the SAME instant as the
            # pinned video, so both finish at the join. It rides the reference
            # machinery for construction; extra_conds_patch relocates its time
            # coordinates onto this clip's own timeline (ending at frame
            # mc_span), which is what turns imitation into continuation.
            a_frames = int(motion_context_audio_frames)
            if a_frames > 0 and mc_cached is not None:
                # the cached latent carries the audio stream too: slice the tail
                # steps directly and the audio VAE round trip goes as well
                ent = mc_cached[0]
                a_lat = ent["audio"]                       # tail buffer
                a_total = int(ent.get("a_total") or a_lat.shape[-1])
                a_base = a_total - int(ent.get("a_kept") or a_lat.shape[-1])
                rt_a = max(1, min(a_total, int(round(a_frames / FPS_HINT * 40.0))))
                # global end step: the pinned VIDEO's end, so both streams finish
                # at the same instant. That is head_end + 1, not the delivery cut
                # -- the bridge frames after it belong to the previous clip,
                # picture and sound together.
                a_end_frame = head_end + 1
                end_g = a_total if a_end_frame >= ent["frames"] else \
                    max(rt_a, min(a_total,
                                  int(round(a_end_frame / FPS_HINT * 40.0))))
                start_g = end_g - rt_a
                if start_g < a_base:                       # older than the buffer
                    start_g, rt_a = a_base, end_g - a_base
                z_a = a_lat[..., start_g - a_base:end_g - a_base].to(
                    comfy.model_management.intermediate_device())
                mc_audio_kf, mc_audio_ref, nudge = mc_audio_block(
                    z_a, int(z_a.shape[-1]), mc_span)
                logging.info("H3-TED: motion context audio sliced from the "
                             "cached latent too — %d steps, no audio VAE round "
                             "trip.%s", int(z_a.shape[-1]),
                             "" if abs(nudge) < 0.05 else
                             " Window end nudged %+.1f ms onto the audio grid."
                             % nudge)
            elif a_frames > 0:
                if mc_snd is None or mc_snd.get("waveform") is None:
                    logging.info("H3-TED: motion context source %r has no "
                                 "soundtrack -- audio context skipped.", mc_file)
                elif audio_vae is None:
                    raise ValueError(
                        "H3-TED: motion context audio needs audio_vae -- wire "
                        "the MiniMax H3 audio VAE in, or set motion_context_audio_frames "
                        "to 0 to continue picture only.")
                else:
                    sr = mc_snd["sample_rate"]
                    # ends with the pinned picture, not at the delivery cut
                    a_end = int(round((head_end + 1) / FPS_HINT * sr))
                    want = int(round(a_frames / FPS_HINT * sr))
                    wf = mc_snd["waveform"][..., max(0, a_end - want):a_end]
                    if wf.shape[-1] <= 0:
                        logging.warning("H3-TED: motion context audio window is "
                                        "empty at the cut point -- audio context skipped.")
                    else:
                        if wf.shape[-1] < want:
                            logging.warning(
                                "H3-TED: motion context audio is %.2fs, shorter "
                                "than the %.2fs window -- pinning what there is.",
                                wf.shape[-1] / sr, want / sr)
                        z_a, rt_a = encode_ref_audio(
                            audio_vae, {"waveform": wf, "sample_rate": sr})
                        if rt_a > 0:
                            mc_audio_kf, mc_audio_ref, nudge = mc_audio_block(
                                z_a, rt_a, mc_span)
                            if abs(nudge) >= 0.05:
                                logging.info("H3-TED: motion context audio "
                                             "window end nudged %+.1f ms onto "
                                             "the audio grid.", nudge)

            # Loop gain: pinned rows are ground truth at 1.0, so the model
            # reproduces them EXACTLY -- artifacts included. Chain that and any
            # blockiness in the pinned tail is copied forward, re-rendered
            # slightly worse, and pinned again: a feedback loop with gain just
            # above 1 (measured: a 16px grid growing ~4%/link). Below 1.0 the
            # rows become "a reference at noise level a" via the same
            # flow-blend + per-row label used for keyframes, so the model
            # REGENERATES that region guided by the previous clip instead of
            # duplicating it. Motion and composition survive; accumulated
            # artifacts do not.
            mcs = max(0.0, min(1.0, float(motion_context_strength)))
            if mcs < 1.0 and mc_keyframes:
                if row_aug_ready():
                    a_lbl = mcs * _VIS_T
                    for i, kf in enumerate(mc_keyframes):
                        kf["noise_aug"] = a_lbl
                        kf["latent"] = flow_blend(kf["latent"], a_lbl,
                                                  MC_NOISE_SEED_BASE + i)
                    logging.info("H3-TED: motion context pinned at strength "
                                 "%.2f (rows labelled %.3f) — the model refreshes the "
                                 "pinned region instead of copying it, which stops "
                                 "artifacts compounding down a chain.", mcs, a_lbl)
                else:
                    for i, kf in enumerate(mc_keyframes):
                        kf["latent"] = weaken_cond_latent(kf["latent"], mcs,
                                                          MC_NOISE_SEED_BASE + i)
                    logging.warning("H3-TED: motion context strength %.2f "
                                    "without the per-row label patch — softened, but "
                                    "expect less clean results than at 1.0.", mcs)

            # The same argument applies to the sound, and more strongly: dulling
            # is THE documented failure of a long chain, and it is exactly what a
            # loop with gain slightly above 1 does. Pinned at 1.0 the model
            # reproduces the tail waveform including whatever the last link
            # smeared; below 1.0 it regenerates that second of audio guided by
            # it. Only available where the sound is a keyframe (current core) --
            # a reference block's label is shared with every other reference.
            if mcs < 1.0 and mc_audio_kf is not None:
                if row_aug_ready():
                    a_lbl = mcs * _AUD_T
                    mc_audio_kf["audio_noise_aug"] = a_lbl
                    mc_audio_kf["audio_latent"] = flow_blend(
                        mc_audio_kf["audio_latent"], a_lbl, MC_AUDIO_SEED)
                else:
                    mc_audio_kf["audio_latent"] = weaken_cond_latent(
                        mc_audio_kf["audio_latent"], mcs, MC_AUDIO_SEED)

            # audio-only, so it goes on the end: the video blocks' order is what
            # gives them their anchors, and this one carries its own
            if mc_audio_kf is not None:
                mc_keyframes.append(mc_audio_kf)

            if first_frame is not None or first_frame_file.strip():
                logging.info("H3-TED: motion context occupies frames 0-%d -- "
                             "first_frame is ignored (the context IS the opening).",
                             mc_span - 1)
                first_frame = None
            # Waypoints inside the pinned head cannot be honoured: those frames
            # are the previous clip's own footage, already decided. This is easy
            # to walk into, because the head only comes into existence when you
            # pick motion continuation AT QUEUE TIME -- the waypoints were placed
            # before it existed. Failing the render over it is the wrong answer,
            # so they slide to the first frame that can actually hold them, in
            # order, without landing on top of each other.
            bad_wp = [e for e in spec if e["index"] < mc_span]
            if bad_wp:
                taken = set(e["index"] for e in spec if e["index"] >= mc_span)
                free = mc_span
                for e in sorted(bad_wp, key=lambda x: x["index"]):
                    while free in taken and free <= frame_count - 2:
                        free += 1
                    if free > frame_count - 2:
                        raise ValueError(
                            "H3-TED: the %d-frame motion-context head plus "
                            "the waypoints leaves no room in a %d-frame clip. Lengthen "
                            "the clip, drop a waypoint, or lower "
                            "motion_context_frames." % (mc_span, frame_count))
                    logging.warning(
                        "H3-TED: middle frame at frame %d sits inside the "
                        "%d-frame motion-context head (frames 0-%d repeat the source "
                        "tail, so nothing can be steered there) -- moved to frame %d "
                        "(%.2fs). Place it later to choose the moment yourself.",
                        e["index"], mc_span, mc_span - 1, free, free / FPS_HINT)
                    e["index"] = free
                    taken.add(free)
                    free += 1
            logging.info("H3-TED: motion context -- %d frames of %r pinned at "
                         "the head as %d cond block(s) at indices %s, audio %s. The "
                         "first %.2fs of the render repeats the source tail; the editor "
                         "trims it on the reel.",
                         run, mc_file,
                         len(mc_keyframes) - (1 if mc_audio_kf is not None else 0),
                         "%d..%d" % (offsets[0], offsets[-1]),
                         ("%d latent steps ending at the join, as %s"
                          % ((mc_audio_kf or mc_audio_ref)["audio_steps"]
                             if mc_audio_kf else mc_audio_ref["ref_audio_t"],
                             "keyframe audio" if mc_audio_kf else "a moved reference"))
                         if (mc_audio_kf or mc_audio_ref) else "off",
                         mc_span / FPS_HINT)

        # Ordered along the timeline so <Picture N> labels read in temporal order.
        # Motion-context blocks come first (they occupy the head) and carry their
        # final latents already -- no image, so they never enter the tokenizer's
        # picture list or the strength/encode loop below.
        images = []
        keyframes = list(mc_keyframes)

        def add(img, index, strength, seed):
            images.append(img)
            keyframes.append({"resolved_frame_index": index, "image": img,
                              "strength": strength, "noise_seed": seed})

        if first_frame is not None:
            # aspect-preserving cover-crop, same as the waypoints and the last
            # frame. A stretch distorts faces and straight lines for the whole
            # clip, since the model follows this frame's geometry; a crop keeps
            # the shapes and loses the edges instead, and first_frame_crop is
            # there to choose WHICH edges when the default framing is wrong.
            add(_resize(first_frame[:1], width, height, "center"), 0,
                first_frame_strength, FIRST_FRAME_NOISE_SEED)
        for img, entry in sorted(zip(mids, spec), key=lambda p: p[1]["index"]):
            # waypoints follow the last frame's convention: aspect-preserving cover-crop.
            # Seed is keyed to the spec line, so reordering waypoints in time does not
            # reshuffle which noise field each one gets.
            add(_resize(img[:1], width, height, "center"), entry["index"],
                entry["strength"], MIDDLE_FRAME_NOISE_SEED_BASE + entry["slot"])
        if last_frame is not None:
            # follower: aspect-preserving cover-crop
            add(_resize(last_frame[:1], width, height, "center"), frame_count - 1,
                last_frame_strength, LAST_FRAME_NOISE_SEED)

        # Reference images: not anchored to a moment, they condition the whole clip.
        # They pack after the keyframes, which is the order extra_conds must rebuild
        # cond_video_latents in.
        ref_items, ref_blocks = [], []
        ref_crops = parse_crop_spec(ref_image_crops, len(ref_slots), "ref_image_crops")
        for n, ((slot, img), strength) in enumerate(zip(ref_slots, ref_strengths)):
            # reference framing keeps the source aspect: pure zoom/pan into the image
            img = apply_crop(img, ref_crops[n])
            resized, block = encode_ref_image(vae, img, width, height, ref_image_size,
                                              ref_megapixels)
            mask = ref_mask_by_slot.get(slot)
            if mask is not None and ref_crops[n] is not None:
                # the mask must follow the same window, or it lands on the wrong
                # pixels of the cropped content (bug-hunt finding)
                m3 = mask if mask.ndim == 3 else mask[None]
                mask = apply_crop(m3[:1].unsqueeze(-1), ref_crops[n]).squeeze(-1)
            seed = REF_NOISE_SEED_BASE + n
            if mask is None:
                if strength < 1.0 and row_aug_ready():
                    block["noise_aug"] = strength * _VIS_T
                    block["latent"] = flow_blend(block["latent"], block["noise_aug"], seed)
                else:
                    block["latent"] = weaken_cond_latent(block["latent"], strength, seed)
            else:
                if float(mask.max()) <= 0.0:
                    logging.warning(
                        "H3-TED: ref_mask_%d is entirely black, so reference "
                        "image %d is fully replaced by noise. If you wired a Load Image "
                        "MASK output from a file with no alpha, that is the cause.",
                        slot, n + 1)
                # scalar strength scales the whole map, so mask and strength compose
                smap = mask_to_latent_grid(mask, block["latent_h"], block["latent_w"]) * strength
                if strength < 1.0 and row_aug_ready():
                    block["noise_aug"] = strength * _VIS_T   # label only; map does the blend
                block["latent"] = weaken_cond_latent_masked(block["latent"], smap, seed)
                if mask_ref_pixels:
                    m = mask_to_pixel_grid(mask, resized.shape[1], resized.shape[2])
                    resized = resized * m + 0.5 * (1.0 - m)   # excluded area -> mid grey
            ref_items.append({"type": "image", "data": resized})
            ref_blocks.append(block)
        if ref_blocks:
            logging.info("H3-TED: %d reference image(s) presented as %s -- use those "
                         "numbers in the prompt.", len(ref_blocks),
                         ", ".join("<Picture %d>" % (len(images) + i + 1)
                                   for i in range(len(ref_blocks))))

        # Reference videos, after the images and before standalone audio -- core's
        # presentation order. Each soundtrack's <Audio j> label is emitted right
        # before its <Video k>, so soundtracks take audio numbers ahead of any
        # standalone audio below.
        video_sources = []
        vid_slots = slot_items(ref_videos)
        _video_file_list = file_lines(ref_video_files)
        if v2v_active:
            # Mutually exclusive tracks: in V2V mode the Motion Transfer
            # reference videos are inactive (kept in the workflow, not loaded).
            if vid_slots or _video_file_list:
                logging.warning(
                    "H3-TED: V2V source is active -- %d reference video(s) are "
                    "ignored in V2V mode (clear V2V to use Motion Transfer).",
                    len(vid_slots) + len(_video_file_list))
            vid_slots = []
            _video_file_list = []
        rv_audios = {} if (v2v_active or ref_video_mute) else (ref_video_audios or {})
        if ref_video_mute and not v2v_active:
            logging.info("H3-TED: ref_video_mute is ON -- reference-video "
                         "soundtracks are not conditioned.")
        stray_va = sorted(set(int(k.rsplit("_", 1)[-1]) for k, v in rv_audios.items()
                              if v is not None)
                          - {s for s, _ in vid_slots})
        if stray_va:
            raise ValueError(
                "H3-TED: ref_video_audio_%d has no same-numbered ref_video_%d "
                "connected -- soundtracks pair by socket number (file-picked videos use "
                "their own embedded audio)." % (stray_va[0], stray_va[0]))
        for slot, framesv in vid_slots:
            video_sources.append((framesv, rv_audios.get("ref_video_audio_%d" % slot), None))
        for fn in _video_file_list:
            # load the whole file so a trim range can start anywhere; the 15s
            # reference cap is applied AFTER the trim below (same result as
            # before when no trim is set).
            framesv, snd = load_input_video(fn, "ref_video_files", max_seconds=None,
                                            fps_mode=ref_video_fps_mode)
            video_sources.append((framesv, None if ref_video_mute else snd, fn))
        if len(video_sources) > 3:
            raise ValueError("H3-TED: %d reference videos supplied -- H3 supports "
                             "at most 3 (sockets + ref_video_files combined)."
                             % len(video_sources))
        # Inactive V2V mode may hold stale specs from the other track: ignore
        # them rather than failing on a count mismatch.
        _rv_spec = "" if v2v_active else ref_video_spec
        _rv_crops = "" if v2v_active else ref_video_crops
        _rv_ranges = "" if v2v_active else ref_video_ranges
        _rv_scales = "" if v2v_active else ref_video_scales
        video_strengths = parse_ref_spec(_rv_spec, len(video_sources), "ref_video_spec")
        video_crops = parse_crop_spec(_rv_crops, len(video_sources), "ref_video_crops")
        video_ranges = parse_video_ranges(_rv_ranges, len(video_sources))
        video_scales = parse_video_scales(_rv_scales, len(video_sources))
        if any(snd is not None for _, snd, _ in video_sources) and audio_vae is None:
            raise ValueError("H3-TED: a reference video has a soundtrack but "
                             "audio_vae is empty. Wire the MiniMax H3 audio VAE in, or use "
                             "a video without audio.")
        n_soundtracks = 0
        video_audio_pairs = []
        for n, ((framesv, snd, src_file), strength) in enumerate(zip(video_sources, video_strengths)):
            # optional trim in SOURCE time, before framing/cropping and the cap
            rng = video_ranges[n]
            if rng is not None:
                before = int(framesv.shape[0])
                framesv, snd = trim_video_seconds(
                    framesv, snd, rng["start"], rng["end"],
                    field="reference video %d" % (n + 1))
                logging.info("H3-TED: reference video %d trimmed to %.2f-%.2fs "
                             "(%d -> %d frames).", n + 1, rng["start"],
                             rng["end"] if rng["end"] > 0 else before / float(FPS_HINT),
                             before, int(framesv.shape[0]))
            if src_file is not None:
                framesv, snd = cap_video_seconds(
                    framesv, snd, REF_VIDEO_MAX_SECONDS, label="reference video %r" % src_file)
            # user framing first (source-aspect zoom/pan), so the canvas rule and
            # MP cap size the REGION the user chose, not the raw footage
            framesv = apply_crop(framesv, video_crops[n])
            vspec = video_scales[n]
            # In loop mode the picture is 17n frames, but a reference video on
            # H3's 17k+5 encode grid may keep up to 17n+5 frames; the loop ring
            # uses the first lap only, so don't drop the last 12 frames early.
            _ref_limit = frame_count + (5 if loop_on else 0)
            has_snd, vitem, block = encode_ref_video(
                vae, audio_vae, framesv, snd, _ref_limit, ref_video_megapixels,
                "reference video %d" % (n + 1), spec=vspec, target_size=(width, height))
            if vspec is not None:
                what = "match target canvas" if vspec.get("mode") == "target" else "%.2fx" % vspec.get("scale", 1.0)
                logging.info("H3-TED: reference video %d size policy %s: %dx%d source -> "
                             "%dx%d reference canvas.", n + 1, what,
                             int(framesv.shape[2]), int(framesv.shape[1]),
                             int(block["latent_w"]) * 16, int(block["latent_h"]) * 16)
            if strength < 1.0 and row_aug_ready():
                block["noise_aug"] = strength * _VIS_T
                block["latent"] = flow_blend(block["latent"], block["noise_aug"],
                                             REF_VIDEO_NOISE_SEED_BASE + n)
            else:
                block["latent"] = weaken_cond_latent(block["latent"], strength,
                                                     REF_VIDEO_NOISE_SEED_BASE + n)
            if block["audio_latent"] is not None:
                block["audio_latent"] = weaken_cond_latent(
                    block["audio_latent"], strength, REF_VIDEO_AUDIO_NOISE_SEED_BASE + n)
            if has_snd:
                ref_items.append({"type": "audio"})
                n_soundtracks += 1
                video_audio_pairs.append([n_soundtracks, n + 1])
            ref_items.append(vitem)
            ref_blocks.append(block)
        if video_sources:
            logging.info("H3-TED: %d reference video(s) presented as %s%s.",
                         len(video_sources),
                         ", ".join("<Video %d>" % (i + 1) for i in range(len(video_sources))),
                         (" with soundtrack(s) %s" % ", ".join(
                             "<Audio %d>" % (i + 1) for i in range(n_soundtracks)))
                         if n_soundtracks else "")

        # Standalone reference audio, after the videos -- the order core's reference
        # node uses. Audio never enters Qwen; it contributes a "<Audio N>: " label to
        # the presentation and its own rows to the DiT.
        ref_audio_list = in_slot_order(ref_audios)
        ref_audio_list += [load_input_audio(fn, "ref_audio_files")
                           for fn in file_lines(ref_audio_files)]
        if len(ref_audio_list) > 3:
            raise ValueError("H3-TED: %d standalone reference audios supplied -- "
                             "H3 supports at most 3 (sockets + ref_audio_files combined)."
                             % len(ref_audio_list))
        if ref_audio_list and audio_vae is None:
            raise ValueError(
                "H3-TED: %d reference audio input(s) connected but audio_vae is "
                "empty. Wire the MiniMax H3 audio VAE into audio_vae."
                % len(ref_audio_list))
        for n, audio in enumerate(ref_audio_list):
            z, ref_audio_t = encode_ref_audio(audio_vae, audio)
            if ref_audio_t <= 0:
                raise ValueError("H3-TED: reference audio %d encoded to zero "
                                 "length. Check the clip is not empty." % (n + 1))
            z = weaken_cond_latent(z, ref_audio_strength, REF_AUDIO_NOISE_SEED_BASE + n)
            ref_items.append({"type": "audio"})
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t,
                               "audio_latent": z})
        if mc_audio_ref is not None:
            # OLDER LAYOUT ONLY -- current core carries this as keyframe audio,
            # which never touches the reference list at all.
            # Always the LAST ref block, and deliberately item-less: the tokenizer
            # never numbers it, so <Audio N> labels stay stable whether or not a
            # context is set. Its rows reach the DiT; extra_conds_patch moves
            # their time coordinates onto the clip's own timeline. It is also
            # excluded from ref_audio_strength -- context is ground truth.
            ref_blocks.append(mc_audio_ref)
            if not extra_conds_patch.install():
                raise RuntimeError(
                    "H3-TED: motion-context audio needs the extra_conds "
                    "patch, which could not be installed. See the log; set "
                    "motion_context_audio_frames to 0 to continue picture only.")
        if ref_audio_list or n_soundtracks or mc_audio_kf or mc_audio_ref:
            # Retry in case the turbo pack loaded after this one. Its adaln row table
            # ignores audio conditioning and dies with a shape mismatch otherwise.
            if not turbo_compat.install() and turbo_compat.turbo_present():
                logging.warning(
                    "H3-TED: ComfyUI-MiniMax-H3-Turbo is loaded but could not be "
                    "patched for audio conditioning. If sampling fails with 'size of "
                    "tensor a (N) must match tensor b (N-1)', that is why -- remove the "
                    "reference audio or the turbo LoRA.")
        if ref_audio_list:
            # soundtracks were labelled first, so standalone numbering starts after them
            logging.info("H3-TED: %d reference audio presented as %s (strength %.2f).",
                         len(ref_audio_list),
                         ", ".join("<Audio %d>" % (n_soundtracks + i + 1)
                                   for i in range(len(ref_audio_list))),
                         ref_audio_strength)

        # ---- Official H3 prompt layout -------------------------------------
        # Everything the node knows is merged here into MiniMax's two documented
        # prompt grammars: base (T2VA/I2VA/FL2VA/L2VA: alignment line + three core
        # fields) or full-reference (Ref2VA: six ordered sections). Middle-frame
        # notes and timed beats are inserted inside the description block, before
        # overall_soundscape / non_diegetic_music, and legacy free-form or
        # motion_transfer: prompts are wrapped / normalised into the same layout.
        beats = parse_timed_text(timed_text, frame_count)
        kf_meta = []
        pic = 1
        if first_frame is not None:
            kf_meta.append({"picture": pic, "role": "first", "time": 0.0})
            pic += 1
        sorted_spec = sorted(spec, key=lambda e: e["index"])
        for entry in sorted_spec:
            kf_meta.append({"picture": pic, "role": "middle",
                            "time": entry["index"] / float(FPS_HINT),
                            "description": entry.get("text", "")})
            pic += 1
        if last_frame is not None:
            kf_meta.append({"picture": pic, "role": "last",
                            "time": (frame_count - 1) / float(FPS_HINT)})
            pic += 1
        frame_notes = []
        note_base = 2 if first_frame is not None else 1
        for off, entry in enumerate(sorted_spec):
            if entry["text"]:
                frame_notes.append({"picture": note_base + off,
                                    "seconds": entry["index"] / float(FPS_HINT),
                                    "text": entry["text"]})
        ref_picture_nums = [len(images) + k + 1 for k in range(len(ref_slots))]
        video_meta = [{"video": i + 1, "audio": None} for i in range(len(video_sources))]
        for a_num, v_num in video_audio_pairs:
            if 1 <= v_num <= len(video_meta):
                video_meta[v_num - 1]["audio"] = a_num
        standalone_audio_nums = [n_soundtracks + k + 1 for k in range(len(ref_audio_list))]
        beat_meta = [{"time": b["index"] / float(FPS_HINT), "text": b["text"]}
                     for b in beats]
        fmt = h3_prompt_spec.format_h3_prompt(
            prompt, frame_count=frame_count, fps=float(FPS_HINT),
            keyframes=kf_meta,
            reference_pictures=ref_picture_nums,
            videos=video_meta,
            standalone_audios=standalone_audio_nums,
            frame_notes=frame_notes,
            beats=beat_meta,
            timed_text_mode=timed_text_mode,
            motion_transfer=(bool(str(motion_transfer_prompt or "").strip())
                             or bool(effective_mt_mode and effective_mt_mode != "off")),
            v2v_active=bool(v2v_active),
        )
        prompt = fmt["prompt"]
        logging.info("H3-TED: prompt formatted as %s [%s]%s.",
                     fmt["mode_label"], " -> ".join(fmt["fields"]),
                     ("; auto-filled: " + ", ".join(fmt["filled"]))
                     if fmt["filled"] else "")
        for fmt_note in fmt["notes"]:
            logging.info("H3-TED: prompt format: %s.", fmt_note)

        text_beats = None
        if beats:
            if timed_text_mode != "text only":
                text_ids = text_ids_fn(clip)
                if text_ids is None:
                    raise ValueError(
                        "H3-TED: timed_text_mode %r needs the MiniMax H3 text "
                        "encoder (its tokenizer exposes _text_ids). Use 'text only' with "
                        "this clip." % timed_text_mode)
                spans = beat_spans(text_ids, prompt, fmt["beat_prefixes"])
                if spans is None:
                    raise ValueError("H3-TED: could not locate the timed_text "
                                     "beats in the tokenised prompt. Use 'text only'.")
                if not extra_conds_patch.install():
                    raise RuntimeError("H3-TED: timed-text anchoring could not be "
                                       "installed. See the log; 'text only' still works.")
                text_beats = [{"start_from_end": s, "stop_from_end": e,
                               "frame_index": b["index"]}
                              for (s, e), b in zip(spans, beats)]

        # The text encoder still sees the full-strength images: weakening the pixel
        # side too would blunt the prompt's own read of the scene, and Qwen's
        # description of a keyframe is a much softer constraint than the condition
        # latent. Only the latents are diluted.
        # The tokenizer's two presentation paths are mutually exclusive -- pass
        # minimax_ref_items and the images= list is ignored outright. Its image branch
        # emits exactly the same '<Picture N>: ' + vision block that images= does, so
        # when references are in play everything goes through ref_items instead:
        # keyframes first (preserving their numbering), then the references. With no
        # references we stay on the stock path, byte-for-byte.
        if ref_items:
            tokens = clip.tokenize(prompt, minimax_ref_items=(
                [{"type": "image", "data": img} for img in images] + ref_items))
        else:
            tokens = clip.tokenize(prompt, images=images)
        cond = clip.encode_from_tokens_scheduled(tokens)
        # the FINAL prompt (frame notes + beats appended) rides along so
        # downstream nodes can locate token spans (H3RegionalPrompt); core
        # ignores unknown cond keys
        cond = node_helpers.conditioning_set_values(cond, {"minimax_prompt_text": prompt})
        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})
            if keyframes and not extra_conds_patch.install():
                raise RuntimeError(
                    "H3-TED: combining reference images with keyframes needs the "
                    "extra_conds merge patch, which could not be installed. See the log. "
                    "Use references OR keyframes alone until resolved.")
        if text_beats:
            cond = node_helpers.conditioning_set_values(cond,
                                                        {"minimax_text_beats": text_beats})

        # Motion timing. parse returns None for the identity, so a stock render never
        # installs the patch and never carries the key.
        warp = h3_time_warp.parse_motion_curve(motion_curve, frame_count, motion_scale)
        if warp is not None:
            if not extra_conds_patch.install():
                raise RuntimeError(
                    "H3-TED: motion_scale / motion_curve need the extra_conds "
                    "patch, which could not be installed. See the log. Set "
                    "motion_scale back to 1.0 and clear motion_curve to render "
                    "without them.")
            logging.info("H3-TED: motion timing -- %s.",
                         h3_time_warp.describe(warp, frame_count, FPS_HINT))
            cond = node_helpers.conditioning_set_values(cond,
                                                        {"minimax_time_warp": warp})

        # Anchored sound: a keyframe that carries audio instead of a picture, so
        # its rows sit at that frame's coordinate and run forward from it. Built
        # last because it is additive -- it takes no picture rows and no <Audio N>
        # label, so nothing above it shifts.
        anchors = parse_sound_anchors(sound_anchors, frame_count)
        if anchors and not h3_core.keyframe_audio():
            logging.warning(
                "H3-TED: sound_anchors needs a ComfyUI whose H3 layout can "
                "anchor audio at a frame (the MiniMaxH3AddGuide change). This "
                "build's cannot, so %d anchored sound(s) are skipped -- the "
                "render is otherwise unaffected. Reference audio still works.",
                len(anchors))
            anchors = []
        if anchors:
            if audio_vae is None:
                raise ValueError(
                    "H3-TED: sound_anchors needs audio_vae -- wire the "
                    "MiniMax H3 audio VAE in, or clear the spec.")
            audio_t_total = round(frame_count / FPS_HINT * 40.0)
            for n, a in enumerate(anchors):
                z, rt = encode_ref_audio(audio_vae, load_input_audio(a["file"],
                                                                     "sound_anchors"))
                if rt <= 0:
                    raise ValueError(
                        "H3-TED: sound_anchors line %d -- %r encoded to zero "
                        "length. Check the file is not empty."
                        % (a["line"], a["file"]))
                # a sound running off the end of the clip has nowhere to go: the
                # rows would sit past the target audio grid entirely
                room = audio_t_total - int(round(MC_FRAME_RESCALE * a["index"]))
                if room < 1:
                    raise ValueError(
                        "H3-TED: sound_anchors line %d anchors at frame %d, "
                        "which is past the end of a %d-frame clip's soundtrack."
                        % (a["line"], a["index"], frame_count))
                if rt > room:
                    logging.info("H3-TED: sound anchor %r is longer than the "
                                 "clip has left at frame %d -- using its first "
                                 "%.2fs.", a["file"], a["index"], room / 40.0)
                    z, rt = z[..., :room].clone(), room
                kf = {"resolved_frame_index": a["index"], "audio_latent": z,
                      "audio_steps": rt}
                s = a["strength"]
                if s < 1.0:
                    if row_aug_ready():
                        kf["audio_noise_aug"] = s * _AUD_T
                        kf["audio_latent"] = flow_blend(z, kf["audio_noise_aug"],
                                                        SOUND_ANCHOR_SEED_BASE + n)
                    else:
                        kf["audio_latent"] = weaken_cond_latent(
                            z, s, SOUND_ANCHOR_SEED_BASE + n)
                keyframes.append(kf)
                logging.info("H3-TED: sound anchor -- %r at frame %d (%.2fs), "
                             "%.2fs long, strength %.2f.", a["file"], a["index"],
                             a["index"] / FPS_HINT, rt / 40.0, s)
            if not turbo_compat.install() and turbo_compat.turbo_present():
                logging.warning(
                    "H3-TED: ComfyUI-MiniMax-H3-Turbo is loaded but could not be "
                    "patched for audio conditioning; anchored sound may fail to "
                    "sample. Remove the turbo LoRA or clear sound_anchors.")

        if keyframes:
            for kf in keyframes:
                if "image" not in kf:
                    continue  # motion-context or sound block: latent already final
                z = vae.encode(kf.pop("image"))
                s = kf.pop("strength")
                seed = kf.pop("noise_seed")
                if s < 1.0 and row_aug_ready():
                    kf["noise_aug"] = s * _VIS_T
                    kf["latent"] = flow_blend(z, kf["noise_aug"], seed)
                else:
                    kf["latent"] = weaken_cond_latent(z, s, seed)
            cond = node_helpers.conditioning_set_values(cond, {
                "minimax_keyframes": keyframes,
                "minimax_frame_count": frame_count,
            })
        # The sigma dial: injected noise raises where the latent ACTUALLY sits on
        # the flow path. Composing "footage noised to b" with the sampler's own
        # start d puts the signal at (1-d)(1-b), i.e. an effective time of
        # 1-(1-d)(1-b). Declaring all of it (1.0) hands the scheduler an honest
        # start -> clean; declaring less makes the model commit fewer steps over
        # already-scrambled content -> the furthest from the source, grain the
        # price. Only meaningful when a v2v source was actually noised.
        # No v2v source = the latent output is an EMPTY latent, which must be
        # denoised in full. Emitting the widget's restyle value there would make
        # a plain t2v/i2v render stop short of finishing (the wired scheduler
        # would start mid-schedule over pure noise).
        out_denoise = float(v2v_denoise)
        if v2v_frames is None:
            if abs(out_denoise - 1.0) > 1e-6:
                logging.info("H3-TED: no v2v source -- emitting denoise 1.0 "
                             "(the v2v_denoise widget's %.2f applies only to a "
                             "restyle).", out_denoise)
            out_denoise = 1.0
        elif float(v2v_noise) > 0.0:
            b = max(0.0, min(1.0, float(v2v_noise)))
            eff = 1.0 - (1.0 - out_denoise) * (1.0 - b)
            declare = max(0.0, min(1.0, float(v2v_noise_declare)))
            out_denoise = min(1.0, out_denoise + declare * (eff - out_denoise))
            logging.info("H3-TED: v2v_denoise %.2f + noise %.2f declared "
                         "%.0f%% -> emitting %.3f (the latent truly sits at %.3f).",
                         float(v2v_denoise), b, declare * 100, out_denoise, eff)

        # --- H3-TED: optional one-stop render ---------------------
        # All four sockets or none.  With none the node is byte-for-byte the
        # H3 Studio director it was copied from: cond / latent / denoise.
        wired = [model, sampler, sigmas, noise]
        frames, audio = None, None
        render_wired = any(x is not None for x in wired)
        if render_wired:
            missing = [name for name, x in
                       zip(("model", "sampler", "sigmas", "noise"), wired)
                       if x is None]
            if missing:
                raise ValueError(
                    "H3-TED: connect ALL of model, sampler, sigmas and "
                    "noise to render inside this node (missing: %s), or leave all "
                    "four disconnected to use it as a director only."
                    % ", ".join(missing))
        # Optional model extensions: generic LoRA stack + pinned Motion Transfer
        # LoRA (only when motion transfer mode is active) + TARA-H3 (runtime
        # detected, never required).  No-op returns the original model object.
        patched_model, _ext_status = h3_motion_ext.prepare_model(
            model,
            motion_transfer_mode=effective_mt_mode,
            motion_video_index=motion_video_index,
            ref_video_count=len(video_sources),
            v2v_active=v2v_active,
            motion_context_active=bool((motion_context_file or "").strip()),
            lora_stack=lora_stack,
            motion_transfer_lora=motion_transfer_lora,
            motion_transfer_lora_name=motion_transfer_lora_name,
            motion_transfer_lora_strength=motion_transfer_lora_strength,
            tara_reference_mode=tara_reference_mode,
            tara_strength=tara_strength,
            tara_window_seconds=tara_window_seconds,
            tara_falloff_seconds=tara_falloff_seconds,
            tara_max_penalty=tara_max_penalty,
            tara_reference_mass=tara_reference_mass,
            tara_strength_scale=tara_strength_scale,
            tara_bias_preset=tara_bias_preset,
            tara_attention_backend=tara_attention_backend,
        )
        if render_wired:
            from .h3_plus import render as _plus_render
            frames, audio = _plus_render(
                model=patched_model, sampler=sampler, sigmas=sigmas, noise=noise,
                positive=cond, latent=latent, vae=vae, audio_vae=audio_vae,
                anime_cadence=anime_cadence, cadence_mode=cadence_mode,
                cadence_pick=cadence_pick,
                cadence_sensitivity=cadence_sensitivity,
                relay_hires=relay_hires, hires_scale=hires_scale,
                hires_sigma=hires_sigma, hires_steps=hires_steps,
                res_cascade=res_cascade, cascade_split=cascade_split,
                cascade_scale=cascade_scale, fast_derope=fast_derope,
                derope_threshold=derope_threshold, derope_sigma=derope_sigma,
                derope_steps=derope_steps, derope_feather=derope_feather,
                context_windows=context_windows, context_length=context_length,
                context_overlap=context_overlap,
                context_fuse_method=context_fuse_method,
                context_freenoise=context_freenoise,
                context_split_conds=context_split_conds,
                context_sequential_steps=context_sequential_steps,
                context_carry_frames=context_carry_frames,
                desmear_enabled=desmear_enabled, desmear_model=desmear_model,
                desmear_motion_mode=desmear_motion_mode,
                desmear_steps=desmear_steps, desmear_sharpen=desmear_sharpen,
                seamless_loop=loop_on, loop_references=loop_refs,
                loop_plays=loop_plays, cadence_camera=cadence_camera,
                cadence_min_hold=cadence_min_hold,
                cadence_max_hold=cadence_max_hold,
                cadence_offset=cadence_offset,
                derope_match_exposure=derope_match_exposure,
                derope_restore_static=derope_restore_static)
        elif context_windows:
            logging.info("H3-TED: context_windows is enabled, but no "
                         "internal render runs (model + sampler + sigmas + noise "
                         "not all connected); wire all four, or patch the model "
                         "with MiniMax H3 Context Windows before the sampler.")
        return io.NodeOutput(cond, latent, out_denoise, frames, audio, patched_model)


class H3StudioExtension(ComfyExtension):
    async def get_node_list(self):
        # Only the H3-TED director is registered from this pack.  The helper
        # nodes of the original H3 Studio (Regional Prompt, Seam Probe, ...)
        # are intentionally NOT registered here: the original pack already
        # provides them, and duplicate node ids would collide.
        return [H3TED]


async def comfy_entrypoint() -> H3StudioExtension:
    return H3StudioExtension()
