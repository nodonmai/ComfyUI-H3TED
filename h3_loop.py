"""Seamless MiniMax H3 loops for H3-TED (circular time, internal render only).

Adapted for H3-TED from darkshark9's ComfyUI-H3-Circular-Loop
(github.com/darkshark9/ComfyUI-H3-Circular-Loop), MIT License,
Copyright (c) 2026 darkshark9.

What is kept here is only the part H3-TED needs: closing H3's rotary time axis
into a ring, turning it against the prompt each step, keeping timed references
in step (or free), and wrapping the video/audio decode around the join. The
experimental "layer shift" method and the standalone ComfyUI nodes are omitted.

The original MIT license notice:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import logging
import math

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.patcher_extension
from comfy.ldm.minimax.model import (
    FRAME_PER_TOKEN, FRAME_RESCALE, MiniMaxH3Model, PackedLayout)

log = logging.getLogger("H3-TED")

FPS = 24
CHUNK_TOKENS = len(FRAME_PER_TOKEN)          # 5 latent tokens per 17-frame chunk
CHUNK_FRAMES = sum(FRAME_PER_TOKEN)          # 17
CHUNK_SPAN = FRAME_RESCALE * CHUNK_FRAMES    # 28.33 units of H3's time axis
OVERLAP_TOKENS = 2                           # causal decoder look-ahead into the next chunk
MIN_CHUNKS = 3                               # 51 loop frames; shorter rounds frequencies too far
AUDIO_PAD = 32                               # latent steps of wrap either side of audio decode
SAMPLES_PER_STEP = 800                       # 32 kHz, 40 steps/s

ON_THE_RING = ("audio", "video", "cond", "cond_audio")
TIMED_REFS = ("ref_img", "ref_audio")
REFERENCES = ("in step", "free")
WRAPPER_KEY = "h3ted_loop_time"


def ring_span(chunks):
    return CHUNK_SPAN * chunks


def ring_audio_steps(chunks):
    return round(ring_span(chunks))


def snap_frequencies(freqs, span):
    """Move each time frequency to the nearest one completing whole turns in `span`."""
    turn = 2.0 * math.pi / span
    return torch.round(freqs / turn) * turn


def ring_turn(step, chunks):
    """Whole-chunk shift of the ring against the prompt at sampling step `step`.

    Golden-ratio ordering spreads consecutive steps around the ring and visits
    every chunk once before repeating.
    """
    places = [i * 0.6180339887498949 % 1.0 for i in range(chunks)]
    return sorted(places).index(places[step % chunks])


def _av_streams(samples, who):
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2:
        raise ValueError(f"{who} needs a MiniMax H3 AV latent (video and audio together)")
    video, audio = samples.tensors
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError(f"{who} needs a MiniMax H3 video latent, got shape {tuple(video.shape)}")
    return video, audio


def trim_loop_latent(latent):
    """Cut the AV latent to a whole number of 17-frame chunks: (latent, chunks)."""
    if latent.get("noise_mask") is not None:
        raise ValueError(
            "H3-TED: seamless_loop cannot use a masked latent (a loop has no head or tail to hold).")
    video, audio = _av_streams(
        latent.get("samples"), "H3-TED: seamless_loop")
    chunks = video.shape[2] // CHUNK_TOKENS
    if chunks < MIN_CHUNKS:
        raise ValueError(
            "H3-TED: seamless_loop needs at least 56 input frames on the 17k+5 grid "
            "(a %d-frame / %d-chunk loop). This latent only makes %d chunk(s) / %d frame(s)."
            % (MIN_CHUNKS * CHUNK_FRAMES, MIN_CHUNKS, chunks, chunks * CHUNK_FRAMES))
    steps = ring_audio_steps(chunks)
    if audio.shape[-1] < steps:
        raise ValueError(
            "H3-TED: seamless_loop audio latent has %d steps but the loop needs %d."
            % (audio.shape[-1], steps))
    out = dict(latent)
    out["samples"] = comfy.nested_tensor.NestedTensor(
        (video[:, :, :chunks * CHUNK_TOKENS].clone(), audio[..., :steps].clone()))
    return out, chunks


class LoopTime:
    """Circular-time patch for one cloned MiniMax H3 model.

    `wrap` runs around each diffusion forward and tracks the packed layout;
    `rope_freqs` stands in for the model's own while it runs.
    """

    def __init__(self, diffusion_model, references="in step"):
        self.dm = diffusion_model
        self.references = references
        self.layout = None
        self.dtype = None
        self.used = False
        self.turn = 0
        self.offset = 0  # added to every turn; proofs rotate the reference ring

    def wrap(self, executor, x, timestep, context, transformer_options={},
             minimax_payload=None, **kwargs):
        payload = dict(minimax_payload or {})
        t, h, w = x[0].shape[2], (x[0].shape[3] + 1) // 2 * 2, (x[0].shape[4] + 1) // 2 * 2
        want = (context.shape[1], t, h, w, x[1].shape[-1])
        layout = payload.get("layout")
        if layout is None or layout.signature != want:
            layout = PackedLayout(*want, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
            payload["layout"] = layout
        self.layout, self.dtype, self.used = layout, context.dtype, False
        sigmas, step = transformer_options.get("sample_sigmas"), 0
        if sigmas is not None:
            step = int((sigmas - (timestep.flatten()[0] / 1000.0).to(sigmas)).abs().argmin())
        self.turn = self.offset + ring_turn(step, max(t // CHUNK_TOKENS, 2))
        try:
            out = executor(x, timestep, context, transformer_options,
                           minimax_payload=payload, **kwargs)
        finally:
            self.layout = None
        if not self.used:
            raise RuntimeError(
                "H3-TED: seamless_loop could not patch this ComfyUI's MiniMax H3 model "
                "(it no longer reads rope_freqs). Update H3-TED for this ComfyUI version "
                "or turn seamless loop off.")
        return out

    def ring_rows(self, layout, device):
        """(row indices, ring positions, ring origins, ring span) for rows on the ring."""
        latent_t, audio_t = layout.signature[1], layout.signature[4]
        if latent_t % CHUNK_TOKENS:
            raise ValueError(
                "H3-TED: seamless_loop sampled a latent that is not the loop's own "
                "(latent tokens %d not a multiple of %d)." % (latent_t, CHUNK_TOKENS))
        span = ring_span(latent_t // CHUNK_TOKENS)
        time = layout.position_ids[:, 0]
        origin = next(float(time[a]) for a, _, kind in layout.segments if kind == "video")
        rows, places, origins = [], [], []
        for a, b, kind in layout.segments:
            index = torch.arange(a, b)
            if kind in ON_THE_RING:
                start = origin
                place = time[a:b] - start
            elif (kind in TIMED_REFS and self.references == "in step"
                  and float(time[a:b].max()) > float(time[a])):
                start = float(time[a])
                place = time[a:b] - start
            else:
                continue
            if kind in ("audio", "ref_audio"):
                place = place * (span / audio_t)
            if kind in TIMED_REFS:
                first_lap = place < span - 1e-6
                index, place = index[first_lap], place[first_lap]
            elif float(place.max()) >= span - 1e-6:
                raise ValueError(
                    "H3-TED: seamless_loop found a guide frame past the end of the loop. "
                    "A loop has no last frame - clear the last frame / waypoint beyond the loop.")
            rows.append(index)
            places.append(place)
            origins.append(torch.full_like(place, start))
        return (torch.cat(rows).to(device), torch.cat(places).to(device),
                torch.cat(origins).to(device), span)

    def rope_freqs(self, position_ids, device):
        """The model's own [S, 96] angles with the time third of ring rows replaced."""
        own = type(self.dm).rope_freqs(self.dm, position_ids, device)
        if self.layout is None or position_ids is not self.layout.position_ids:
            return own
        rows, place, origin, span = self.ring_rows(self.layout, device)
        freqs = comfy.model_management.cast_to(self.dm.rope.inv_freq, device=device).double()
        n, half = freqs.shape[0], own.shape[-1] // 2

        table = own.clone()
        angles = (origin[:, None] * freqs
                  + (place + self.turn * CHUNK_SPAN)[:, None]
                  * snap_frequencies(freqs, span)).remainder(2.0 * math.pi).to(table.dtype)
        table[rows, :n] = angles
        table[rows, half:half + n] = angles
        self.used = True
        return table


def loop_model(model, references="in step"):
    """Return a cloned model whose time axis is closed into a circular loop."""
    if references not in REFERENCES:
        raise ValueError("H3-TED: unknown loop reference timing %r; use one of %s."
                         % (references, ", ".join(REFERENCES)))
    dm = model.get_model_object("diffusion_model")
    if not isinstance(dm, MiniMaxH3Model) or not hasattr(dm, "rope_freqs"):
        raise ValueError("H3-TED: seamless_loop needs a MiniMax H3 video model.")
    m = model.clone()
    ring = LoopTime(dm, references)
    m.add_object_patch("diffusion_model.rope_freqs", ring.rope_freqs)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                           WRAPPER_KEY, ring.wrap)
    return m


def decode_ring_frames(vae, video):
    """[B, 24, 5n, h, w] -> [17n, H, W, 3], every chunk boundary blended alike."""
    chunks = video.shape[2] // CHUNK_TOKENS
    if video.shape[2] % CHUNK_TOKENS:
        raise ValueError(
            "H3-TED: seamless_loop decoder expects a multiple of %d video tokens, got %d."
            % (CHUNK_TOKENS, video.shape[2]))
    wide = bool(getattr(getattr(vae, "first_stage_model", None), "noncausal", False))
    lead = 2 if wide else 1
    after = lead * CHUNK_TOKENS if wide else OVERLAP_TOKENS
    images = vae.decode(torch.cat(
        [video[:, :, -lead * CHUNK_TOKENS:], video, video[:, :, :after]], dim=2))
    images = images.reshape(-1, *images.shape[-3:])
    first, count = lead * CHUNK_FRAMES, chunks * CHUNK_FRAMES
    if images.shape[0] < first + count:
        raise RuntimeError(
            "H3-TED: seamless_loop VAE returned %d frames, the loop needs %d."
            % (images.shape[0], first + count))
    return images[first:first + count]


def resample_ring(wave, length):
    """Band-limited resample of one period of a periodic signal to `length` samples."""
    have = wave.shape[-1]
    if have == length:
        return wave
    return torch.fft.irfft(torch.fft.rfft(wave.double()), n=length).mul_(length / have).to(wave.dtype)


def decode_ring_audio(audio_vae, audio, frames):
    """[B, 32, 2, A] -> one period of stereo sound, exactly as long as the picture."""
    steps = audio.shape[-1]
    pad = min(AUDIO_PAD, steps)
    wave = audio_vae.decode(torch.cat(
        [audio[..., -pad:], audio, audio[..., :pad]], dim=-1)).movedim(-1, 1)
    wave = wave[..., pad * SAMPLES_PER_STEP:(pad + steps) * SAMPLES_PER_STEP]
    rate = getattr(audio_vae, "audio_sample_rate_output",
                   getattr(audio_vae, "audio_sample_rate", 32000))
    wave = resample_ring(wave, round(frames / FPS * rate))
    std = torch.std(wave, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    return {"waveform": wave / std, "sample_rate": rate}


def decode_loop_frames(vae, latent):
    """Ring-decode the video stream of a latents dict."""
    video, _ = _av_streams(latent.get("samples"), "H3-TED: seamless_loop decoder")
    return decode_ring_frames(vae, video)


def decode_loop_audio(audio_vae, latent, frames):
    """Ring-decode the audio stream of a latents dict to `frames` picture frames."""
    _, audio = _av_streams(latent.get("samples"), "H3-TED: seamless_loop decoder")
    return decode_ring_audio(audio_vae, audio, frames)
