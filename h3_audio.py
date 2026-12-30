"""Audio resampling helper that needs nothing beyond ComfyUI core.

ComfyUI ships ``comfy.audio.resample`` (a TorchAudio-compatible band-limited
sinc resampler licensed BSD-2-Clause inside core), so H3-TED never imports the
separate ``torchaudio`` package. If a core build lacks ``comfy.audio.resample``
we fall back to torch linear interpolation; no extra pip package is required.
"""
import torch


def resample(waveform, orig_freq, new_freq):
    """Resample a [..., L] waveform along the last dimension."""
    try:
        orig = int(round(float(orig_freq)))
        new = int(round(float(new_freq)))
    except (TypeError, ValueError):
        return waveform
    if orig <= 0 or new <= 0 or orig == new:
        return waveform
    try:
        import comfy.audio as _comfy_audio
        fn = getattr(_comfy_audio, "resample", None)
        if fn is not None:
            return fn(waveform, orig, new)
    except Exception:
        pass
    want = int(round(waveform.shape[-1] * float(new) / float(orig)))
    if want <= 0:
        return waveform[..., :0]
    shape = waveform.shape
    flat = waveform.reshape(-1, 1, shape[-1]).float()
    out = torch.nn.functional.interpolate(flat, size=want, mode="linear", align_corners=False)
    return out.reshape(*shape[:-1], want).to(waveform.dtype)
