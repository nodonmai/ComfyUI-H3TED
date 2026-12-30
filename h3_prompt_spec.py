"""Official MiniMax H3 prompt formatting (deterministic, no model calls).

Two prompt grammars are covered, matching MiniMax's two official guides:

Base mode (T2VA / I2VA / FL2VA / L2VA):
    [fixed alignment instruction line for I2VA / FL2VA / L2VA]
    <blank line>
    integrated_multimodal_description: Shot 1 ...
    overall_soundscape: ...
    non_diegetic_music: ...

Full-reference mode (Ref2VA), when reference images / videos / audio are
attached (or the text already uses reference sections):
    subject_definitions:
    summary:
    retention_analysis:
    detailed_description:
    overall_soundscape:
    non_diegetic_music:

The backend sends the string returned by ``format_h3_prompt`` verbatim to the
H3 text encoder, and the editor's Preview Prompt Plan shows the same string.
Everything here is plain string processing.
"""

from __future__ import annotations

import re

BASE_FIELDS = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)
REF_FIELDS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)
REF_META_FIELDS = ("subject_definitions", "summary", "retention_analysis")
ALL_FIELDS = set(BASE_FIELDS) | set(REF_FIELDS)

_FIELD_RE = re.compile(
    r"^[ \t]*(integrated_multimodal_description|overall_soundscape|non_diegetic_music|"
    r"subject_definitions|summary|retention_analysis|detailed_description)[ \t]*:[ \t]*(.*)$",
    re.I,
)
_FRAMING_RE = re.compile(r"\[H3 REFERENCE FRAMING\]([\s\S]*?)\[/H3 REFERENCE FRAMING\]", re.I)
_SHOT_BRACKET_RE = re.compile(r"\[\s*Shot\s+(\d+)\s*\]", re.I)
_SHOT_NUM_RE = re.compile(r"\bShot\s+(\d+)\b", re.I)
_ALIGN_PREFIX_1 = "For the target video, at 0.00 seconds into the target video,"
_ALIGN_PREFIX_2 = "How the reference pictures align with the target video"

DEFAULT_SOUNDSCAPE = "Natural ambience and physical action sounds match the visible scene."
DEFAULT_MUSIC = "N/A"

TASK_TYPE_ORDER = (
    "keyframe completion",
    "reference generation",
    "video editing",
    "video continuation",
    "audio reuse",
    "audio reference",
)
_VALID_VIS_RETENTION = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")
_VALID_AUD_RETENTION = ("fully_copy", "partially_copy", "reference", "weak_reference")
_TASK_PREFIX_RE = re.compile(
    r"^\s*(" + "|".join(re.escape(t) for t in TASK_TYPE_ORDER) + r")"
    r"((?:\s*\+\s*(?:" + "|".join(re.escape(t) for t in TASK_TYPE_ORDER) + r"))*)\s*",
    re.I,
)


def _norm(text):
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n")


def _clean_body(text):
    lines = [ln.rstrip() for ln in _norm(text).split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).strip()


def _strip_leading_alignment(text):
    """Drop a previously generated alignment instruction from a body start."""
    lines = _norm(text).split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and (lines[0].strip().startswith(_ALIGN_PREFIX_1)
                     or lines[0].strip().startswith(_ALIGN_PREFIX_2)):
        lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
    return "\n".join(lines).strip()


def parse_h3_prompt(text):
    """Split a prompt into free text, official fields and framing-block lines."""
    raw = _norm(text)
    framing_lines = []

    def _take_framing(m):
        for ln in m.group(1).split("\n"):
            s = ln.strip()
            if s:
                framing_lines.append(s)
        return "\n"

    raw = _FRAMING_RE.sub(_take_framing, raw)
    # strip a previous alignment line sitting at the top of the prompt
    raw = _strip_leading_alignment(raw)

    preamble = []
    sections = {}
    section_lines = {}
    order = []
    current = None
    legacy_header = False
    for line in raw.split("\n"):
        if line.strip() == "motion_transfer:":
            legacy_header = True
            current = None
            continue
        m = _FIELD_RE.match(line)
        if m:
            name = m.group(1).lower()
            rest = m.group(2).strip()
            if name not in section_lines:
                sections[name] = []
                section_lines[name] = []
                order.append(name)
            elif rest or any(x.strip() for x in section_lines[name]):
                # duplicate heading: keep both bodies separated
                sections[name].append("")
            sections[name].append(rest)
            current = name
        else:
            if current is None:
                preamble.append(line)
            else:
                sections[current].append(line)
    bodies = {name: _clean_body("\n".join(lines)) for name, lines in sections.items()}
    pre = _clean_body("\n".join(preamble))
    pre = _strip_leading_alignment(pre)
    for name in ("integrated_multimodal_description", "detailed_description"):
        if name in bodies:
            bodies[name] = _strip_leading_alignment(bodies[name])
    return {
        "preamble": pre,
        "sections": bodies,
        "order": [n for n in order if n in bodies],
        "framing_lines": framing_lines,
        "legacy_header": legacy_header,
    }


def _max_shot_number(text):
    nums = [int(m.group(1)) for m in _SHOT_NUM_RE.finditer(_norm(text))]
    return max(nums) if nums else 1


def _normalize_shot_markers(text):
    return _SHOT_BRACKET_RE.sub(lambda m: "Shot %s" % m.group(1), _norm(text))


def _duration_str(frame_count, fps):
    try:
        frames = float(frame_count)
        f = float(fps) or 24.0
        if frames > 0 and f > 0:
            return "%.2f" % (frames / f)
    except Exception:
        pass
    return "0.00"


def build_alignment_line(keyframes, frame_count, fps=24.0, text_for_shots=""):
    """Return (variant, alignment_line_or_None) for a base-mode prompt."""
    first = None
    last = None
    for kf in keyframes or []:
        role = str(kf.get("role") or "").lower()
        pic = kf.get("picture")
        try:
            pic = int(pic)
        except (TypeError, ValueError):
            continue
        if role == "first" and first is None:
            first = pic
        elif role == "last":
            last = pic
    if first is None and last is None:
        return "T2VA", None
    if first is not None and last is None:
        return "I2VA", (
            "For the target video, at 0.00 seconds into the target video, "
            "<Picture %d> (from Shot 1) is fully referenced." % first)
    last_shot = max(1, _max_shot_number(text_for_shots))
    dur = _duration_str(frame_count, fps)
    if first is not None and last is not None:
        return "FL2VA", (
            "How the reference pictures align with the target video \u2014 "
            "Picture %d (from Shot 1) aligns with the 0.00-second mark of the target video; "
            "Picture %d (from Shot %d) aligns with the %s-second mark of the target video."
            % (first, last, last_shot, dur))
    return "L2VA", (
        "How the reference pictures align with the target video \u2014 "
        "<Picture %d> (from Shot %d) aligns with the %s-second mark of the target video."
        % (last, last_shot, dur))


def _ref_pictures_from_section(text, token_kind="Picture"):
    return set(int(m.group(1)) for m in re.finditer(r"<%s\s+(\d+)>" % token_kind, _norm(text)))


def _task_types_for(ctx):
    types = []
    if ctx["keyframes"]:
        types.append("keyframe completion")
    if ctx["reference_pictures"] or ctx["videos"] or ctx.get("ref_mode_hint"):
        if not types or ctx["reference_pictures"] or ctx["videos"]:
            types.append("reference generation")
    if ctx["standalone_audios"] or any(v.get("audio") is not None for v in ctx["videos"]):
        types.append("audio reference")
    if not types:
        types.append("reference generation")
    # preserve canonical order and uniqueness
    ordered = [t for t in TASK_TYPE_ORDER if t in types]
    return " + ".join(ordered)


def _ensure_summary_prefix(body, ctx):
    body = _clean_body(body)
    prefix = "[%s]" % _task_types_for(ctx)
    if not body:
        labels = []
        labels += ["<Picture %d>" % int(k.get("picture")) for k in ctx["keyframes"]
                   if k.get("picture") is not None]
        labels += ["<Picture %d>" % int(n) for n in ctx["reference_pictures"]]
        labels += ["<Video %d>" % int(v.get("video")) for v in ctx["videos"]]
        aud = [v.get("audio") for v in ctx["videos"] if v.get("audio") is not None]
        aud += list(ctx["standalone_audios"])
        labels += ["<Audio %d>" % int(n) for n in aud]
        tail = " The target video follows the detailed description"
        if labels:
            tail += " using " + ", ".join(labels)
        return prefix + tail + "."
    if body.startswith("["):
        return body
    m = _TASK_PREFIX_RE.match(body)
    if m:
        tasks = m.group(1) + m.group(2)
        rest = body[m.end():].strip()
        return "[%s]%s%s" % (tasks, " " if rest else "", rest)
    return prefix + " " + body


def _normalize_retention_markers(body):
    s = _norm(body)
    s = re.sub(r"\bmotion_and_camera_only\b", "partially_preserved", s, flags=re.I)
    s = re.sub(r"\bmotion_only\b", "partially_preserved", s, flags=re.I)
    return _clean_body(s)


def _default_subject_lines(ctx):
    lines = []
    for kf in ctx["keyframes"]:
        pic = kf.get("picture")
        if pic is None:
            continue
        role = str(kf.get("role") or "").lower()
        t = float(kf.get("time") or 0.0)
        if role == "first":
            lines.append("<Picture %d> is the first frame of the target video." % int(pic))
        elif role == "last":
            lines.append("<Picture %d> is the last frame of the target video." % int(pic))
        else:
            line = "<Picture %d> is a keyframe of the target video at %.2f seconds." % (int(pic), t)
            desc = str(kf.get("description") or "").strip().rstrip(".")
            if desc:
                line += " %s." % desc
            lines.append(line)
    for f in ctx["framing_lines"]:
        if re.search(r"<(?:Picture|Video|Audio|Subject)\s+\d+>", f):
            lines.append(f if f.endswith((".", "!", "?")) else f + ".")
    for n in ctx["reference_pictures"]:
        tok = "<Picture %d>" % int(n)
        if not any(tok in ln for ln in lines):
            lines.append("%s is a reference image for the target video." % tok)
    for v in ctx["videos"]:
        tok = "<Video %d>" % int(v.get("video"))
        if not any(tok in ln for ln in lines):
            if ctx.get("motion_transfer"):
                lines.append("%s is the motion, timing and camera reference for the target video." % tok)
            else:
                lines.append("%s is a reference video for the target video." % tok)
    for v in ctx["videos"]:
        a = v.get("audio")
        if a is None:
            continue
        tok = "<Audio %d>" % int(a)
        if not any(tok in ln for ln in lines):
            lines.append("%s is the synchronized audio track of <Video %d>." % (tok, int(v.get("video"))))
    for n in ctx["standalone_audios"]:
        tok = "<Audio %d>" % int(n)
        if not any(tok in ln for ln in lines):
            lines.append("%s is a reference audio signal for the target video." % tok)
    return "\n".join(lines)


def _default_retention_lines(ctx):
    lines = []
    # keyframe anchors
    for kf in ctx["keyframes"]:
        pic = kf.get("picture")
        if pic is None:
            continue
        role = str(kf.get("role") or "").lower()
        t = float(kf.get("time") or 0.0)
        if role == "first":
            lines.append("<Picture %d> (Shot 1 first frame): fully_preserved - the supplied first frame anchors the opening." % int(pic))
        elif role == "last":
            lines.append("<Picture %d> (last frame of the target video): fully_preserved - the supplied last frame anchors the ending." % int(pic))
        else:
            lines.append("<Picture %d> (keyframe at %.2f seconds): fully_preserved - the supplied keyframe anchors that moment." % (int(pic), t))
    for f in ctx["framing_lines"]:
        m = re.match(r"\s*<Picture\s+(\d+)>", f)
        if m:
            tok = "<Picture %s>" % m.group(1)
            if not any(ln.startswith(tok) for ln in lines):
                lines.append("%s: partially_preserved - it guides the defined visible content of the target video." % tok)
    for n in ctx["reference_pictures"]:
        tok = "<Picture %d>" % int(n)
        if not any(ln.startswith(tok + ":") or ln.startswith(tok + " (") for ln in lines):
            lines.append("%s: partially_preserved - it guides the visible content of the target video." % tok)
    for v in ctx["videos"]:
        tok = "<Video %d>" % int(v.get("video"))
        if ctx.get("motion_transfer"):
            lines.append("%s: partially_preserved - its motion, timing and camera guide the target video while target subjects and scene are generated." % tok)
        else:
            lines.append("%s: partially_preserved - it guides the visible content of the target video." % tok)
    for v in ctx["videos"]:
        a = v.get("audio")
        if a is None:
            continue
        lines.append("<Audio %d>: reference - the synchronized track guides the target audio without copying the original signal." % int(a))
    for n in ctx["standalone_audios"]:
        lines.append("<Audio %d>: reference - it guides the target audio without copying the original signal." % int(n))
    return "\n".join(lines)


def _insert_description_text(prompt, addition, mode):
    """Append text to the description body, before the audio fields.

    Returns (new_prompt, prefix_before, prefix_after).  The two prefixes are
    exact prefixes of new_prompt so token-based beat spans can be measured.
    """
    add = str(addition or "").strip()
    if not add:
        return prompt, prompt, prompt
    # the formatter always puts overall_soundscape after a blank line
    m = re.search(r"\n\n(?=overall_soundscape[ \t]*:)", prompt)
    pos = m.start() if m else len(prompt)
    before = prompt[:pos]
    sep = "" if (not before or before.endswith((" ", "\n", "\t"))) else " "
    ins = sep + add
    new_prompt = before + ins + prompt[pos:]
    prefix_before = before
    prefix_after = before + ins
    return new_prompt, prefix_before, prefix_after


def _compose_base(parsed, ctx, alignment, description_body, soundscape, music):
    parts = []
    if alignment:
        parts.append(alignment)
        parts.append("")
    parts.append("integrated_multimodal_description: " + description_body)
    parts.append("")
    parts.append("overall_soundscape: " + soundscape)
    parts.append("")
    parts.append("non_diegetic_music: " + music)
    return "\n".join(parts)


def _compose_ref(subject_defs, summary, retention, detailed, soundscape, music):
    sections = [
        ("subject_definitions", subject_defs),
        ("summary", summary),
        ("retention_analysis", retention),
        ("detailed_description", detailed),
        ("overall_soundscape", soundscape),
        ("non_diegetic_music", music),
    ]
    parts = []
    for i, (name, body) in enumerate(sections):
        if i:
            parts.append("")
        parts.append(name + ":")
        if body:
            parts.append(body)
    return "\n".join(parts)


def format_h3_prompt(text, *, frame_count=124, fps=24.0, keyframes=None,
                     reference_pictures=None, videos=None, standalone_audios=None,
                     frame_notes=None, beats=None, timed_text_mode="text only",
                     motion_transfer=False, v2v_active=False, reference_mode=None):
    """Format a prompt into the official MiniMax H3 layout.

    ``keyframes``: list of dicts {picture, role: first|middle|last, time, description?}
    ``reference_pictures``: list of <Picture N> numbers for attached reference images
    ``videos``: list of dicts {video: N, audio: <Audio N> or None}
    ``standalone_audios``: list of <Audio N> numbers
    ``frame_notes``: list of {picture, seconds, text}
    ``beats``: list of {time, text} (already sorted; timed_text_mode respected)
    Returns a dict with prompt/mode/variant/fields/filled/notes/beat_prefixes.
    """
    parsed = parse_h3_prompt(text)
    sec = dict(parsed["sections"])
    keyframes = list(keyframes or [])
    reference_pictures = [int(n) for n in (reference_pictures or []) if str(n).strip() != ""]
    parsed_videos = []
    for v in (videos or []):
        try:
            vn = int(v.get("video"))
        except (TypeError, ValueError, AttributeError):
            continue
        audio = v.get("audio")
        try:
            audio = int(audio) if audio is not None and str(audio).strip() != "" else None
        except (TypeError, ValueError):
            audio = None
        parsed_videos.append({"video": vn, "audio": audio})
    videos = parsed_videos
    standalone_audios = [int(n) for n in (standalone_audios or []) if str(n).strip() != ""]

    has_refs = bool(reference_pictures or videos or standalone_audios)
    ref_sections_present = any(k in sec for k in REF_META_FIELDS + ("detailed_description",))
    use_ref = bool(reference_mode) if reference_mode is not None else (
        has_refs or ref_sections_present or parsed["legacy_header"])

    ctx = {
        "keyframes": keyframes,
        "reference_pictures": reference_pictures,
        "videos": videos,
        "standalone_audios": standalone_audios,
        "framing_lines": list(parsed["framing_lines"]),
        "motion_transfer": bool(motion_transfer),
        "v2v_active": bool(v2v_active),
        "ref_mode_hint": bool(ref_sections_present or parsed["legacy_header"]),
    }

    filled = []
    notes = []

    # ---- description body (shared by both modes) --------------------------
    structured = [p for p in (sec.get("integrated_multimodal_description", ""),
                              sec.get("detailed_description", "")) if p.strip()]
    pre = parsed["preamble"].strip()
    if pre and structured:
        # track prompt text preceded a structured Global/Motion prompt: merge
        # it into the first description block (drop a duplicate Shot 1 marker
        # on the structured side so the merged block opens Shot 1 once)
        b0 = structured[0]
        m = re.match(r"^\s*(?:\[\s*)?Shot\s+1\b[ \t]*", b0, re.I)
        if m:
            b0 = b0[m.end():].lstrip()
        desc = (pre + (" " + b0 if b0 else "")).strip()
        if len(structured) > 1:
            desc += "\n\n" + "\n\n".join(structured[1:])
    else:
        desc_parts = ([pre] if pre else []) + structured
        desc = "\n\n".join(p for p in desc_parts if p.strip()).strip()
    desc = _normalize_shot_markers(desc)
    if not desc:
        desc = "Shot 1"
        notes.append("description was empty - added a minimal Shot 1 opening")
    elif use_ref:
        if not re.search(r"\bShot\s+\d+\b", desc, re.I):
            desc = "Shot 1 " + desc
    else:
        if not re.match(r"^\s*(?:\[\s*)?Shot\s+1\b", desc, re.I):
            desc = "Shot 1 " + desc

    # ---- audio fields ------------------------------------------------------
    soundscape = sec.get("overall_soundscape", "").strip()
    if not soundscape:
        soundscape = DEFAULT_SOUNDSCAPE
        filled.append("overall_soundscape")
    music = sec.get("non_diegetic_music", "").strip()
    if not music:
        music = DEFAULT_MUSIC
        filled.append("non_diegetic_music")

    # ---- order / preamble notes -------------------------------------------
    if parsed["preamble"] and (sec.get("integrated_multimodal_description")
                               or sec.get("detailed_description")):
        notes.append("free text before the fields was merged into the description")
    if not parsed["order"] and parsed["preamble"]:
        notes.append("free-form prompt wrapped into the official H3 field layout")

    if use_ref:
        subject_defs = _clean_body(sec.get("subject_definitions", ""))
        if not subject_defs:
            subject_defs = _default_subject_lines(ctx)
            if subject_defs:
                filled.append("subject_definitions")
        else:
            # append missing default definitions only for labels that are not
            # already mentioned anywhere in the existing definitions
            extras = []
            for line in _default_subject_lines(ctx).split("\n"):
                m = re.match(r"\s*(<(?:Picture|Video|Audio)\s+\d+>)", line)
                if m and m.group(1) not in subject_defs:
                    extras.append(line)
            if extras:
                subject_defs = subject_defs + "\n" + "\n".join(extras)
        summary = _ensure_summary_prefix(sec.get("summary", ""), ctx)
        if not sec.get("summary", "").strip():
            filled.append("summary")
        retention = _normalize_retention_markers(sec.get("retention_analysis", ""))
        if not retention:
            retention = _default_retention_lines(ctx)
            if retention:
                filled.append("retention_analysis")
        prompt = _compose_ref(subject_defs, summary, retention, desc, soundscape, music)
        variant = "Ref2VA"
        ff = list(REF_FIELDS)
        alignment = None
        desc_field = "detailed_description"
        # order note
        wanted = [f for f in ("subject_definitions", "summary", "retention_analysis",
                              "detailed_description", "overall_soundscape", "non_diegetic_music")
                  if f in sec]
        if parsed["order"] and [f for f in parsed["order"] if f in REF_FIELDS] != [
                f for f in REF_FIELDS if f in parsed["order"]]:
            notes.append("sections were reordered into the official Ref2VA order")
        del wanted
    else:
        variant, alignment = build_alignment_line(keyframes, frame_count, fps, desc)
        prompt = _compose_base(parsed, ctx, alignment, desc, soundscape, music)
        ff = list(BASE_FIELDS)
        desc_field = "integrated_multimodal_description"
        # order note for base fields
        seen_base = [f for f in parsed["order"] if f in ("integrated_multimodal_description",
                                                         "overall_soundscape", "non_diegetic_music")]
        if seen_base and seen_base != [f for f in BASE_FIELDS if f in seen_base]:
            notes.append("fields were reordered into the official base order")

    # ---- frame notes + timed beats go inside the description body ----------
    for note in (frame_notes or []):
        try:
            pic = int(note.get("picture"))
        except (TypeError, ValueError, AttributeError):
            continue
        txt = str(note.get("text") or "").strip().rstrip(".")
        if not txt:
            continue
        try:
            seconds = float(note.get("seconds") or 0.0)
        except (TypeError, ValueError):
            seconds = 0.0
        frag = "<Picture %d> at %.1f seconds: %s." % (pic, seconds, txt)
        prompt, _b, _a = _insert_description_text(prompt, frag, "reference" if use_ref else "base")

    beat_prefixes = []
    for beat in (beats or []):
        txt = str(beat.get("text") or "").strip()
        if not txt:
            continue
        try:
            seconds = float(beat.get("time", beat.get("index", 0.0)))
        except (TypeError, ValueError):
            seconds = 0.0
        body = txt.rstrip(".")
        if str(timed_text_mode) == "rope only":
            frag = body + "."
        else:
            # backend passes time = index / fps; preview passes the same
            frag = "At %.1f seconds: %s." % (seconds, body)
        prompt, before, after = _insert_description_text(prompt, frag, "reference" if use_ref else "base")
        beat_prefixes.append((before, after))

    mode = "reference" if use_ref else "base"
    mode_label = ("Ref2VA (full-reference)" if use_ref else
                  {"T2VA": "T2VA (text to video+audio)",
                   "I2VA": "I2VA (first frame)",
                   "FL2VA": "FL2VA (first + last frame)",
                   "L2VA": "L2VA (last frame)"}.get(variant, variant))
    return {
        "prompt": prompt,
        "mode": mode,
        "variant": variant,
        "mode_label": mode_label,
        "alignment": alignment or "",
        "fields": ff,
        "filled": filled,
        "notes": notes,
        "beat_prefixes": beat_prefixes,
        "description_field": desc_field,
    }


def compose_and_format(prompt="", v2v_prompt="", motion_transfer_prompt="",
                       v2v_active=False, **kwargs):
    """Convenience wrapper: active track prompt first, Global Prompt appended."""
    primary = (v2v_prompt if v2v_active else motion_transfer_prompt) or ""
    primary = primary.strip()
    global_text = (prompt or "").strip()
    if primary:
        raw = primary if not global_text else (primary + "\n\n" + global_text)
        track = "V2V" if v2v_active else "Motion Transfer"
        appended = bool(global_text)
    else:
        raw = (prompt or "")
        track = None
        appended = False
    res = format_h3_prompt(raw, v2v_active=bool(v2v_active), **kwargs)
    res["track_prompt"] = track or ""
    res["global_appended"] = bool(appended)
    return res
