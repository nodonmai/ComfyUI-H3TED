"""Optional Motion Transfer extensions for H3-TED.

Everything in this module is strictly additive:

* the base H3 motion-transfer path (reference videos + prompt) works with no
  LoRA and no TARA installed;
* a user-managed LoRA stack is applied to a CLONED model in listed order;
* the special Motion Transfer v2 LoRA row is applied only when Motion Transfer
  mode is active AND the user enables it;
* TARA-H3 is detected at runtime through ComfyUI's node registry and patched on
  top of the LoRA stack.  If it is missing, fails to load, or conflicts with
  V2V / Motion Context, the base model is returned unchanged with a clear log.

TARA-H3 is a separate companion pack (GPL-3.0).  No TARA code is copied or
vendored here; we only call its public node class when installed.
"""

from __future__ import annotations

import inspect
import json
import logging
import os

MOTION_TRANSFER_MODES = ["off", "native", "tara", "native + tara"]

# Strings mirror the installed TARA-H3 node's option lists.  The backend filters
# keyword arguments against TARA's signature, so harmless differences in a
# future version do not break the call.
TARA_REFERENCE_MODES = [
    "redistribute (any LoRA)",
    "content (TARA LoRA)",
    "bias only (any LoRA)",
]
TARA_STRENGTH_SCALES = ["fixed", "auto (reference resolution)"]
TARA_BIAS_PRESETS = [
    "full",
    "blocks 0-11 (fast)",
    "sigma >= 0.90 (fast)",
    "custom",
]
TARA_ATTENTION_BACKENDS = [
    "auto (fastest)",
    "flash partitions (no compile)",
    "flex (original)",
    "comfy kitchen (experimental)",
    "sage partitions",
    "sage fused (triton)",
    "flash augmented (one pass)",
]
TARA_DEFAULTS = {
    "reference_mode": "redistribute (any LoRA)",
    "strength": 2.0,
    "window_seconds": 0.2,
    "falloff_seconds": 0.25,
    "max_penalty": 10.0,      # Motion Transfer v2 workflow value (TARA node default 6)
    "reference_mass": 0.8,    # Motion Transfer v2 workflow value (TARA node default 1)
    "strength_scale": "fixed",
    "bias_preset": "full",
    "attention_backend": "auto (fastest)",
}

# Motion Context / PrefixStream-inspired widgets are stored now so the schema is
# stable; the continuation engine reads them in a later phase.
MOTION_CONTEXT_PRESETS = [
    "legacy keyframe pin",
    "light guard",
    "one-take",
    "talking head",
]
MOTION_CONTEXT_AUDIO_MODES = ["match video handover", "custom tail", "off"]

TARA_NODE_ID = "TARAH3TemporalAlignment"
_MOTION_LORA_HINTS = ("motion_transfer", "motion-transfer", "motiontransfer")
_DEFAULT_MOTION_LORA_BASENAME = "minimax_h3_motion_transfer_v2.0_ref2va_fro99.safetensors"


# ---------------------------------------------------------------------------
# LoRA discovery / stack parsing
# ---------------------------------------------------------------------------
def _lora_list():
    try:
        import folder_paths
        return list(folder_paths.get_filename_list("loras") or [])
    except Exception:
        return []


def is_motion_lora_name(name):
    s = str(name or "").lower()
    return any(h in s for h in _MOTION_LORA_HINTS)


def motion_lora_list(loras=None):
    loras = _lora_list() if loras is None else list(loras)
    return [n for n in loras if is_motion_lora_name(n)]


def pick_default_motion_lora(options):
    options = list(options or [])
    if not options:
        return "none"
    for o in options:
        if os.path.basename(str(o).replace("\\", "/")).lower() == _DEFAULT_MOTION_LORA_BASENAME:
            return o
    for o in options:
        low = str(o).lower()
        if "motion_transfer" in low and "v2" in low:
            return o
    return options[0]


def motion_lora_options(loras=None):
    return motion_lora_list(loras) or ["none"]


def resolve_motion_lora_name(name, loras=None):
    """Return a concrete LoRA name, or '' when no motion LoRA exists.

    Empty / 'none' means auto-pick the preferred Motion Transfer v2 file.
    """
    name = str(name or "").strip()
    loras = _lora_list() if loras is None else list(loras)
    if name and name.lower() != "none":
        return name
    options = motion_lora_list(loras)
    if not options:
        return ""
    return pick_default_motion_lora(options)


def parse_lora_stack(spec):
    """Parse the hidden ``lora_stack`` widget into normalized rows.

    Accepted input: JSON array of objects ``{"name", "strength", "enabled"}``
    (``lora_name``/``file`` are accepted aliases), or a JSON array of filename
    strings (strength 1.0, enabled).  Disabled rows are preserved so the editor
    can round-trip them, but are never applied.
    """
    if spec is None:
        return []
    if isinstance(spec, list):
        raw = spec
    else:
        text = str(spec).strip()
        if not text:
            return []
        try:
            raw = json.loads(text)
        except Exception as exc:
            raise ValueError(
                "H3-TED: lora_stack must be a JSON array of "
                '{"name", "strength", "enabled"} rows (%s).' % exc)
        if not isinstance(raw, list):
            raise ValueError(
                "H3-TED: lora_stack must be a JSON array of LoRA rows.")
    rows = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            name, strength, enabled = item, 1.0, True
        elif isinstance(item, dict):
            name = item.get("name", item.get("lora_name", item.get("file", "")))
            strength = item.get("strength", 1.0)
            enabled = item.get("enabled", True)
        else:
            raise ValueError(
                "H3-TED: lora_stack row %d must be an object or a filename." % (i + 1))
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() not in ("", "0", "false", "no", "off")
        try:
            strength = float(strength)
        except (TypeError, ValueError):
            raise ValueError(
                "H3-TED: lora_stack row %d strength must be a number." % (i + 1))
        if strength != strength or strength in (float("inf"), float("-inf")):
            raise ValueError(
                "H3-TED: lora_stack row %d strength must be finite." % (i + 1))
        if not -100.0 <= strength <= 100.0:
            raise ValueError(
                "H3-TED: lora_stack row %d strength must be -100..100." % (i + 1))
        if not isinstance(name, str):
            raise ValueError(
                "H3-TED: lora_stack row %d name must be a filename." % (i + 1))
        name = name.strip()
        if enabled and not name:
            raise ValueError(
                "H3-TED: lora_stack row %d is enabled but has no filename." % (i + 1))
        rows.append({"name": name, "strength": strength, "enabled": bool(enabled)})
    return rows


def format_lora_stack(rows):
    """Serialize normalized rows for the hidden widget (not used by backend)."""
    out = []
    for r in rows or []:
        out.append({"name": r.get("name", ""), "strength": float(r.get("strength", 1.0)),
                    "enabled": bool(r.get("enabled", True))})
    return json.dumps(out, ensure_ascii=False)


def _active_rows(rows):
    return [r for r in rows
            if r.get("enabled", True) and r.get("name") and abs(float(r.get("strength", 1.0))) > 1e-9]


# ---------------------------------------------------------------------------
# Per-track prompt composition
# ---------------------------------------------------------------------------
def compose_track_prompt(prompt="", v2v_prompt="", motion_transfer_prompt="",
                         v2v_active=False):
    """Resolve the final prompt from Global Prompt + the active track prompt.

    V2V and Motion Transfer are mutually exclusive:
      * v2v_active  -> v2v_prompt is primary; motion_transfer_prompt ignored.
      * otherwise   -> motion_transfer_prompt is primary when filled.
    Global Prompt is appended after the primary track prompt as shared extra
    direction.  Empty primary falls back to Global Prompt unchanged.

    Returns ``(final_prompt, track_label_or_None, global_appended)``.
    """
    primary = (v2v_prompt if v2v_active else motion_transfer_prompt) or ""
    primary = primary.strip()
    global_text = (prompt or "").strip()
    if primary:
        final = primary if not global_text else (primary + "\n\n" + global_text)
        return final, ("V2V" if v2v_active else "Motion Transfer"), bool(global_text)
    return (prompt or ""), None, False


# ---------------------------------------------------------------------------
# Model patching
# ---------------------------------------------------------------------------
def _apply_lora_row(model, row):
    import folder_paths
    import comfy.sd
    import comfy.utils

    name = row["name"]
    strength = float(row["strength"])
    path = folder_paths.get_full_path_or_raise("loras", name)
    lora, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0,
                                            lora_metadata=metadata)
    return model


def apply_lora_stack(model, rows):
    """Apply active rows to a cloned model in order.

    Rows flagged ``optional`` (the special Motion Transfer LoRA row) are
    skipped with a warning when their file is missing or fails to load, so
    base H3 motion transfer can still run.  Regular user rows raise.
    """
    if model is None:
        return model
    out = model
    for row in rows or []:
        if not row.get("enabled", True):
            continue
        if not row.get("name") or abs(float(row.get("strength", 1.0))) <= 1e-9:
            continue
        try:
            out = _apply_lora_row(out, row)
            logging.info("H3-TED: applied LoRA %r at strength %.2f.",
                         row["name"], float(row["strength"]))
        except Exception as exc:
            if row.get("optional"):
                logging.warning(
                    "H3-TED: optional Motion Transfer LoRA %r could not be "
                    "applied (%s: %s); continuing without it.",
                    row.get("name"), type(exc).__name__, exc)
                continue
            if isinstance(exc, ValueError):
                raise
            raise ValueError("H3-TED: could not apply LoRA %r (%s: %s)."
                             % (row.get("name"), type(exc).__name__, exc)) from exc
    return out


def tara_node_class():
    try:
        import nodes
        return (getattr(nodes, "NODE_CLASS_MAPPINGS", {}) or {}).get(TARA_NODE_ID)
    except Exception:
        return None


def tara_available():
    return tara_node_class() is not None


def _filter_kwargs(fn, kwargs):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def apply_tara(model, *, motion_video_index=1, strength=None, window_seconds=None,
               falloff_seconds=None, max_penalty=None, reference_mode=None,
               reference_mass=None, strength_scale=None, bias_preset=None,
               attention_backend=None, loaded_lora_names=None):
    """Patch TARA-H3's temporal alignment onto a cloned model if available.

    Returns ``(model, info)``.  Any failure or absence is non-fatal: the
    incoming model is returned unchanged so native H3 motion transfer works.
    """
    info = {"applied": False, "reason": ""}
    cls = tara_node_class()
    if cls is None:
        info["reason"] = "TARA-H3 is not installed (TARAH3TemporalAlignment not found)"
        logging.warning(
            "H3-TED: Motion Transfer mode requested TARA-H3, but the TARA-H3 "
            "companion pack is not installed. Continuing with base H3 motion transfer.")
        return model, info

    strength = TARA_DEFAULTS["strength"] if strength is None else float(strength)
    window_seconds = TARA_DEFAULTS["window_seconds"] if window_seconds is None else float(window_seconds)
    falloff_seconds = TARA_DEFAULTS["falloff_seconds"] if falloff_seconds is None else float(falloff_seconds)
    max_penalty = TARA_DEFAULTS["max_penalty"] if max_penalty is None else float(max_penalty)
    reference_mode = reference_mode or TARA_DEFAULTS["reference_mode"]
    reference_mass = TARA_DEFAULTS["reference_mass"] if reference_mass is None else float(reference_mass)
    strength_scale = strength_scale or TARA_DEFAULTS["strength_scale"]
    bias_preset = bias_preset or TARA_DEFAULTS["bias_preset"]
    attention_backend = attention_backend or TARA_DEFAULTS["attention_backend"]

    try:
        motion_video_index = int(motion_video_index)
    except (TypeError, ValueError):
        motion_video_index = 1
    if motion_video_index < 1:
        motion_video_index = 1

    if str(reference_mode).lower().startswith("content"):
        names = [str(n).lower() for n in (loaded_lora_names or [])]
        if not any("tara" in n for n in names):
            logging.warning(
                "H3-TED: TARA reference_mode %r is trained for a TARA-trained "
                "LoRA; no TARA LoRA appears active. Use 'redistribute (any LoRA)' for "
                "base H3 / Motion Transfer v2 unless you loaded a TARA LoRA.",
                reference_mode)

    kwargs = {
        "motion_video_index": motion_video_index,
        "strength": strength,
        "window_seconds": window_seconds,
        "falloff_seconds": falloff_seconds,
        "max_penalty": max_penalty,
        "attention_backend": attention_backend,
        "strength_scale": strength_scale,
        "bias_preset": bias_preset,
        "reference_mode": reference_mode,
        "reference_mass": reference_mass,
        "reference_token_drop": 0.0,   # Token Drop is intentionally not exposed
    }
    try:
        node = cls()
        fn = getattr(node, "apply", None)
        if fn is None:
            raise RuntimeError("TARA node has no apply() method")
        call_kwargs = _filter_kwargs(fn, kwargs)
        out = fn(model, **call_kwargs)
        if isinstance(out, (tuple, list)):
            out = out[0] if out else model
        else:
            out = getattr(out, "result", out)
            if isinstance(out, (tuple, list)):
                out = out[0] if out else model
        if out is None:
            out = model
        info["applied"] = True
        logging.info(
            "H3-TED: TARA-H3 applied (video <%s>, mode=%s, strength=%.2f, "
            "window=%.2fs, falloff=%.2fs, max_penalty=%.1f, mass=%.2f).",
            motion_video_index, reference_mode, strength, window_seconds,
            falloff_seconds, max_penalty, reference_mass)
        return out, info
    except Exception as exc:
        info["reason"] = "%s: %s" % (type(exc).__name__, exc)
        logging.warning(
            "H3-TED: TARA-H3 could not be applied (%s); continuing with base "
            "H3 motion transfer without TARA.", info["reason"])
        return model, info


def prepare_model(model, *, motion_transfer_mode="off", motion_video_index=1,
                  ref_video_count=0, v2v_active=False, motion_context_active=False,
                  lora_stack="[]", motion_transfer_lora=False,
                  motion_transfer_lora_name="", motion_transfer_lora_strength=1.0,
                  tara_reference_mode=None, tara_strength=None,
                  tara_window_seconds=None, tara_falloff_seconds=None,
                  tara_max_penalty=None, tara_reference_mass=None,
                  tara_strength_scale=None, tara_bias_preset=None,
                  tara_attention_backend=None, loras=None):
    """Apply optional LoRA + TARA extensions and return ``(model, status)``.

    The original ``model`` is returned untouched when nothing is active.  The
    function never requires TARA or the Motion Transfer LoRA to be present.
    """
    status = {
        "mode": "off", "loras_applied": [], "loras_skipped": [],
        "tara_requested": False, "tara_applied": False, "tara_reason": "",
        "motion_lora": None,
    }
    mode = str(motion_transfer_mode or "off").strip()
    if mode not in MOTION_TRANSFER_MODES:
        logging.warning("H3-TED: unknown motion_transfer_mode %r -- using 'off'.", mode)
        mode = "off"
    status["mode"] = mode

    rows = parse_lora_stack(lora_stack)
    active_generic = _active_rows(rows)

    # Special pinned Motion Transfer LoRA row: only when mode is active AND the
    # user explicitly enabled it.  It runs before the user's own stack.
    combined = []
    motion_row = None
    if mode != "off" and bool(motion_transfer_lora):
        loras_list = _lora_list() if loras is None else list(loras)
        name = resolve_motion_lora_name(motion_transfer_lora_name, loras_list)
        if not name:
            logging.warning(
                "H3-TED: Motion Transfer LoRA is enabled, but no matching LoRA "
                "file (motion_transfer) was found in ComfyUI/models/loras; continuing "
                "with base H3 motion transfer.")
        else:
            motion_row = {
                "name": name, "strength": float(motion_transfer_lora_strength),
                "enabled": True, "optional": True,
            }
            combined.append(motion_row)
    combined.extend(active_generic)
    status["motion_lora"] = motion_row["name"] if motion_row else None

    if model is None:
        if combined or mode in ("tara", "native + tara"):
            logging.warning(
                "H3-TED: LoRA stack / TARA requested, but the MODEL input is not "
                "connected. Connect model (for the internal render or the model output) "
                "to apply these extensions.")
        return None, status

    patched = model
    applied_names = []
    for row in combined:
        before = patched
        patched = apply_lora_stack(patched, [row])
        if patched is not before:
            applied_names.append(row["name"])
            status["loras_applied"].append(row["name"])
        else:
            status["loras_skipped"].append(row["name"])

    if mode in ("tara", "native + tara"):
        status["tara_requested"] = True
        idx = int(motion_video_index) if str(motion_video_index).strip() else 1
        if ref_video_count <= 0:
            status["tara_reason"] = "no reference video is connected"
            logging.warning(
                "H3-TED: TARA-H3 needs a reference video (<Video N>) as the motion "
                "guide; none is connected. Continuing with base H3 motion transfer.")
        elif idx < 1 or idx > ref_video_count:
            status["tara_reason"] = "motion_video_index out of range"
            logging.warning(
                "H3-TED: TARA motion_video_index is %s but only %d reference "
                "video(s) are connected; TARA skipped, base H3 motion transfer continues.",
                idx, ref_video_count)
        elif v2v_active:
            status["tara_reason"] = "V2V is active"
            logging.warning(
                "H3-TED: TARA-H3 is disabled while a V2V source is active "
                "(TARA needs the reference video as the motion guide and V2V replaces the "
                "latent). Continuing with base H3 V2V / motion transfer.")
        elif motion_context_active:
            status["tara_reason"] = "Motion Context is active"
            logging.warning(
                "H3-TED: TARA-H3 is disabled while Motion Context is active "
                "(pinned tail keyframes conflict with TARA's reference alignment). "
                "Continuing with base H3 motion transfer.")
        else:
            tara_model, info = apply_tara(
                patched,
                motion_video_index=idx,
                strength=tara_strength,
                window_seconds=tara_window_seconds,
                falloff_seconds=tara_falloff_seconds,
                max_penalty=tara_max_penalty,
                reference_mode=tara_reference_mode,
                reference_mass=tara_reference_mass,
                strength_scale=tara_strength_scale,
                bias_preset=tara_bias_preset,
                attention_backend=tara_attention_backend,
                loaded_lora_names=applied_names,
            )
            patched = tara_model
            status["tara_applied"] = bool(info.get("applied"))
            status["tara_reason"] = info.get("reason", "")
    return patched, status


# ---------------------------------------------------------------------------
# Browser status endpoint (capability detection for the editor UI)
# ---------------------------------------------------------------------------
def status_payload():
    loras = _lora_list()
    motion = motion_lora_list(loras)
    return {
        "tara": tara_available(),
        "tara_node": TARA_NODE_ID,
        "loras": loras,
        "motion_loras": motion,
        "default_motion_lora": pick_default_motion_lora(motion) if motion else "none",
        "motion_transfer_modes": list(MOTION_TRANSFER_MODES),
        "tara_reference_modes": list(TARA_REFERENCE_MODES),
        "tara_strength_scales": list(TARA_STRENGTH_SCALES),
        "tara_bias_presets": list(TARA_BIAS_PRESETS),
        "tara_attention_backends": list(TARA_ATTENTION_BACKENDS),
        "tara_defaults": dict(TARA_DEFAULTS),
        "motion_context_presets": list(MOTION_CONTEXT_PRESETS),
        "motion_context_audio_modes": list(MOTION_CONTEXT_AUDIO_MODES),
    }


def register():
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    try:
        routes = PromptServer.instance.routes
    except Exception:
        return

    @routes.get("/h3ted/motion_status")
    async def h3ted_motion_status(request):
        try:
            return web.json_response(status_payload())
        except Exception as exc:
            return web.json_response({"error": "%s: %s" % (type(exc).__name__, exc)},
                                     status=500)

    @routes.post("/h3ted/format_prompt")
    async def h3ted_format_prompt(request):
        """Preview endpoint: format the editor's current prompt exactly like
        the backend does before sending it to the H3 text encoder."""
        try:
            data = await request.json()
            if not isinstance(data, dict):
                return web.json_response({"error": "JSON object expected"}, status=400)
            from . import h3_prompt_spec
            prompt = str(data.get("prompt") or "")
            v2v_active = bool(data.get("v2v_active"))
            raw, track_label, global_appended = compose_track_prompt(
                prompt,
                str(data.get("v2v_prompt") or ""),
                str(data.get("motion_transfer_prompt") or ""),
                v2v_active,
            )
            try:
                frame_count = int(data.get("frame_count") or 124)
            except (TypeError, ValueError):
                frame_count = 124
            result = h3_prompt_spec.format_h3_prompt(
                raw,
                frame_count=frame_count,
                fps=float(data.get("fps") or 24.0),
                keyframes=data.get("keyframes") or [],
                reference_pictures=data.get("reference_pictures") or [],
                videos=data.get("videos") or [],
                standalone_audios=data.get("standalone_audios") or [],
                frame_notes=data.get("frame_notes") or [],
                beats=data.get("beats") or [],
                timed_text_mode=str(data.get("timed_text_mode") or "text only"),
                motion_transfer=bool(data.get("motion_transfer")),
                v2v_active=v2v_active,
            )
            result["track_prompt"] = track_label or ""
            result["global_appended"] = bool(global_appended)
            result.pop("beat_prefixes", None)   # preview does not need internals
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"error": "%s: %s" % (type(exc).__name__, exc)},
                                     status=500)
