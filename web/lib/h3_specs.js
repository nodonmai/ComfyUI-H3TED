// Pure spec parsing/formatting shared by the timeline editor and tests.
// Mirrors the Python parsers in h3_studio.py (parse_middle_spec, parse_timed_text,
// parse_ref_spec) including comma handling, clamping and banker's rounding.
// Keep this module free of DOM/ComfyUI imports so it can run in plain Node.

export const FPS = 24;
export const AUTO_MIDDLE_STRENGTH = 1.0;   // MUST match h3_studio.py

// ComfyUI's ImageScale resampler names, in the order the keyframe inspector
// offers them. The server route maps these onto PIL.
export const RESIZE_METHODS = ["lanczos", "bicubic", "bilinear", "area", "nearest-exact"];

export function snapFrameCount(length) {
    let n = Math.max(5, Math.round(length));
    while (n % 17 !== 5) n++;
    return n;
}

export function videoLatentT(frameCount) {
    // mirrors comfy_extras.nodes_minimax_h3.video_latent_t
    return frameCount <= 5 ? 2 : Math.floor((frameCount - 5) / 17) * 5 + 2;
}

export function snapChunkFrames(frameCount, min) {
    // H3 context windows sit on the 17k+5 frame grid (5, 22, 39, ..., 124, ...).
    // Floor to that grid exactly like comfy_extras.nodes_minimax_h3.video_latent_t,
    // then clamp to the widget minimum: off-grid values floor to the same chunk
    // the sampler will actually use.
    const lo = Math.max(5, Number(min) || 5);
    const n = Math.max(0, Math.floor((Number(frameCount) - 5) / 17));
    return Math.max(lo, n * 17 + 5);
}

export function contextWindowCount(totalLatents, windowLatents, overlapLatents) {
    // mirrors comfy.context_windows.create_windows_static_standard
    if (totalLatents <= windowLatents) return 1;
    const delta = Math.max(1, windowLatents - overlapLatents);
    let count = 0;
    for (let s = 0; s < totalLatents; s += delta) {
        count++;
        if (s + windowLatents >= totalLatents) break;
    }
    return count;
}

// De-rope UI presets. Values are written into the existing four widgets, so
// the backend stays unchanged and Manual keeps working with any workflow.
export const DEROPE_PRESETS = {
    light:    { threshold: 0.16, sigma: 0.35, steps: 3, feather: 2 },
    balanced: { threshold: 0.09, sigma: 0.45, steps: 4, feather: 3 },
    high:     { threshold: 0.05, sigma: 0.60, steps: 6, feather: 5 },
};
export const DEROPE_MODES = ["light", "balanced", "high", "auto", "manual"];
export const DEROPE_MODE_LABELS = {
    light: "Light", balanced: "Balanced", high: "High", auto: "Auto", manual: "Manual",
};
export const DEROPE_HINTS = {
    light: "Light: subtle cleanup \u2014 only clear fast motion, gentle redraw.",
    balanced: "Balanced: sustained fast motion, moderate redraw.",
    high: "High: catches more motion and redraws more freely (slower).",
    manual: "Manual: uses the fields as typed \u2014 De-rope finds fast-motion frames and redraws them; motion trigger sets how fast a burst must be, redraw strength sets how freely it is redrawn.",
};

export function autoDeropeSettings(opts) {
    // Metadata-only adaptive preset: picks the same four dials from work size
    // and clip length. It cannot inspect the footage before a render, so it
    // errs toward balanced motion sensitivity; High is there for known-fast cuts.
    const o = opts || {};
    const num = (v, fallback) => {
        const x = Number(v);
        return v != null && v !== "" && Number.isFinite(x) ? x : fallback;
    };
    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    const frames = clamp(Math.round(num(o.frameCount, 124)), 5, 3600);
    const duration = frames / FPS;
    const baseW = clamp(num(o.width, 1344), 32, 16384);
    const baseH = clamp(num(o.height, 768), 32, 16384);
    const mul = clamp(num(o.resMultiplier, 1), 0.1, 5);
    const hires = o.relayHires ? clamp(num(o.hiresScale, 1.5), 1, 3) : 1;
    const cascade = o.resCascade ? clamp(num(o.cascadeScale, 1.5), 0.5, 3) : 1;
    const scale = mul * hires * cascade;
    const width = clamp(Math.round(baseW * scale / 32) * 32, 32, 16384);
    const height = clamp(Math.round(baseH * scale / 32) * 32, 32, 16384);
    const megapixels = (width * height) / 1e6;
    let workload = frames * megapixels;   // frame-megapixels, approximates redraw cost
    let windows = 1;
    if (o.contextWindows) {
        const winF = snapChunkFrames(Math.max(22, num(o.contextLength, 124)), 22);
        const ovlF = snapChunkFrames(Math.max(5, num(o.contextOverlap, 39)), 5);
        const winLat = Math.max(7, videoLatentT(winF));
        const ovlLat = Math.max(0, Math.min(videoLatentT(ovlF), winLat - 5));
        windows = contextWindowCount(videoLatentT(frames), winLat, ovlLat);
        if (windows > 1) workload *= 1 + 0.2 * (windows - 1);
    }
    // Longer clips: slightly more sensitive gate so fast beats late in the shot
    // are not missed (floored at 0.06 to avoid gating ordinary motion).
    let threshold = clamp(0.09 - clamp((duration - 4) * 0.002, 0, 0.025), 0.06, 0.12);
    threshold = Math.round(threshold / 0.005) * 0.005;
    threshold = Math.round(threshold * 1000) / 1000;
    // Lower effective resolution can redraw a bit more freely; high resolution
    // gets a gentler redraw so detail is preserved.
    let sigma = clamp(0.45 + clamp((1.0 - megapixels) * 0.06, -0.05, 0.05), 0.30, 0.65);
    sigma = Math.round(sigma * 20) / 20;          // widget step is 0.05
    // Spend more steps on small/cheap clips, fewer on heavy long/high-res renders.
    const steps = workload <= 40 ? 6 : workload <= 90 ? 5
        : workload <= 220 ? 4 : workload <= 520 ? 3 : 2;
    // Longer clips get a wider splice feather; bounded to the clip and to 10f.
    const geomCap = Math.max(1, Math.floor(frames / 8));
    const feather = Math.max(1, Math.min(10, Math.round(2 + duration / 4), geomCap));
    return { threshold, sigma, steps, feather, frames, duration, width, height,
        megapixels, windows };
}

// Top 10 dialogue languages offered by the Beat "Set as dialogue" control
// (English first). Any other language name can be typed in as a custom one.
export const DIALOGUE_LANGUAGES = [
    "English", "Spanish", "Japanese", "French", "Italian",
    "German", "Portuguese", "Korean", "Chinese", "Russian",
];
export const DIALOGUE_QUOTE_PAIRS = {
    "\"": "\"", "\u201c": "\u201d", "\u2018": "\u2019", "'": "'",
};

export function wrapDialogueSelection(value, start, end, language) {
    // Turn selected words in a raw prompt/beat into H3's spoken format:
    // <d>[Language] words</d> (same shape the voice-line composer writes).
    // Quotes are for text visible on screen, so matching quotes around the
    // selection are folded in and dropped. Returns null when nothing usable
    // is selected.
    const text = String(value ?? "");
    let a = Math.max(0, Math.min(text.length, Math.floor(Number(start) || 0)));
    let b = Math.max(a, Math.min(text.length, Math.floor(Number(end) || 0)));
    if (b <= a) return null;
    const lang = String(language ?? "").trim() || "English";
    const isPair = (open, close) => !!open && !!close && DIALOGUE_QUOTE_PAIRS[open] === close;
    const stripQuotes = (s) => (isPair(s[0], s[s.length - 1]) ? s.slice(1, -1).trim() : s);

    // If the selection sits inside an existing <d> block, retag that whole
    // block instead of nesting a second <d>.
    const openAt = text.lastIndexOf("<d>", a);
    const prevClose = text.lastIndexOf("</d>", a);
    if (openAt >= 0 && prevClose < openAt) {
        const closeAt = text.indexOf("</d>", b);
        if (closeAt >= 0) {
            const inner = text.slice(openAt + 3, closeAt);
            const m = inner.match(/^\s*\[[^\]]*\]\s*([\s\S]*?)\s*$/);
            let words = stripQuotes((m ? m[1] : inner).trim());
            if (!words) return null;
            const replacement = `<d>[${lang}] ${words}</d>`;
            return {
                value: text.slice(0, openAt) + replacement + text.slice(closeAt + 4),
                start: openAt, end: openAt + replacement.length,
            };
        }
    }

    while (a < b && /\s/.test(text[a])) a++;
    while (b > a && /\s/.test(text[b - 1])) b--;
    if (b <= a) return null;
    let words = text.slice(a, b);
    if (isPair(words[0], words[words.length - 1])) {
        words = words.slice(1, -1).trim();
    } else if (isPair(text[a - 1], text[b])) {
        a -= 1;
        b += 1;
    }
    if (!words) return null;
    words = stripQuotes(words);
    const whole = words.match(/^<d>\s*\[[^\]]*\]\s*([\s\S]*?)\s*<\/d>$/);
    if (whole) words = stripQuotes(whole[1].trim());
    if (!words) return null;
    const replacement = `<d>[${lang}] ${words}</d>`;
    return {
        value: text.slice(0, a) + replacement + text.slice(b),
        start: a, end: a + replacement.length,
    };
}

export function splitN(line, maxParts) {
    // python str.split(",", maxsplit): remainder kept intact in the last part
    const parts = [];
    let rest = line;
    for (let i = 0; i < maxParts - 1; i++) {
        const at = rest.indexOf(",");
        if (at < 0) break;
        parts.push(rest.slice(0, at));
        rest = rest.slice(at + 1);
    }
    parts.push(rest);
    return parts.map((p) => p.trim());
}

export function specLines(text) {
    return String(text ?? "").split(/\r?\n/).map((l) => l.trim())
        .filter((l) => l && !l.startsWith("#"));
}

export function roundHalfEven(x) {
    // half-UP, matching python's int(floor(x+0.5)) — banker's rounding collapsed
    // half-frame positions a whole frame apart into spurious duplicates
    return Math.floor(x + 0.5);
}

export function posToIndex(pos, frameCount) {
    return roundHalfEven(pos <= 1.0 ? pos * (frameCount - 1) : pos);
}

export function parseMiddleSpec(text, count, frameCount) {
    // -> {entries: [{frac, strength, desc}], auto} in SLOT order, or {error}
    if (!count) return { entries: [], auto: true };
    let lines = specLines(text);
    let auto = false;
    if (count && !lines.length) {
        auto = true;
        lines = Array.from({ length: count },
            (_, i) => `${((i + 1) / (count + 1)).toFixed(4)}, ${AUTO_MIDDLE_STRENGTH}`);
    }
    const lo = 1, hi = Math.max(1, frameCount - 2);
    const entries = [];
    for (const line of lines) {
        const p = splitN(line, 3);
        if (p.length < 2) return { error: `needs 'position, strength': ${line}` };
        const pos = parseFloat(p[0]), strength = parseFloat(p[1]);
        if (!isFinite(pos) || !isFinite(strength)) return { error: `not a number: ${line}` };
        if (strength < 0 || strength > 2) return { error: `strength out of range: ${line}` };
        const index = Math.min(Math.max(posToIndex(pos, frameCount), lo), hi);
        entries.push({ index, strength, desc: p[2] || "" });
    }
    if (entries.length !== count) {
        // pure COUNT mismatch with well-formed lines: recoverable — the caller
        // pairs what parsed and lets reconcile rewrite the spec (a socket
        // rewire used to lock the editor into a permanent error here)
        return { entries: entries.map((e) => ({ frac: e.index / (frameCount - 1),
            strength: e.strength, desc: e.desc })),
            error: `${entries.length} line(s) for ${count} frame(s)`, countOnly: true };
    }
    if (new Set(entries.map((e) => e.index)).size !== entries.length) {
        if (!auto) return { error: "two middle frames on the same frame index" };
        const used = new Set();
        for (const e of entries) {   // mirror python: nudge auto collisions apart
            while (used.has(e.index)) e.index++;
            if (e.index > hi) return { error: `clip too short for ${entries.length} middle frames` };
            used.add(e.index);
        }
    }
    return { entries: entries.map((e) => ({ frac: e.index / (frameCount - 1), strength: e.strength, desc: e.desc })), auto };
}

export function formatMiddleSpec(entries, frameCount) {
    // unique indices, python raises on duplicates — nudge collisions apart,
    // bounded to the interior (an unbounded nudge could write frac 1.0)
    const used = new Set();
    const hi = Math.max(1, frameCount - 2);
    return entries.map((e) => {
        let idx = Math.min(Math.max(roundHalfEven(e.frac * (frameCount - 1)), 1), hi);
        while (used.has(idx) && idx < hi) idx++;
        while (used.has(idx) && idx > 1) idx--;
        used.add(idx);
        const base = `${(idx / (frameCount - 1)).toFixed(4)}, ${e.strength.toFixed(2)}`;
        // a newline in a description would split the spec line and corrupt it
        const desc = (e.desc || "").replace(/\s*\r?\n\s*/g, " ").trim();
        return desc ? `${base}, ${desc}` : base;
    }).join("\n");
}

export function parseTimedText(text, frameCount) {
    const out = [];
    for (const line of specLines(text)) {
        const p = splitN(line, 2);
        if (p.length < 2 || !p[1]) return { error: `needs 'position, text': ${line}` };
        const pos = parseFloat(p[0]);
        if (!isFinite(pos)) return { error: `position not a number: ${line}` };
        const index = Math.min(Math.max(posToIndex(pos, frameCount), 0), frameCount - 1);
        out.push({ frac: index / (frameCount - 1), text: p[1] });
    }
    out.sort((a, b) => a.frac - b.frac);
    return { entries: out };
}

export function formatTimedText(entries, frameCount) {
    return entries.filter((e) => e.text.trim())
        .map((e) => `${(roundHalfEven(e.frac * (frameCount - 1)) / (frameCount - 1)).toFixed(4)}, ${e.text.replace(/\s*\r?\n\s*/g, " ").trim()}`)
        .join("\n");
}

export function parseRefSpec(text, count) {
    if (!count) return { entries: [], auto: true };
    let lines = specLines(text);
    if (count && !lines.length) return { entries: Array(count).fill(1.0), auto: true };
    const entries = [];
    for (const line of lines) {
        const s = parseFloat(splitN(line, 2)[0]);
        if (!isFinite(s)) return { error: `not a number: ${line}` };
        if (s < 0 || s > 2) return { error: `out of range: ${line}` };
        entries.push(s);
    }
    if (entries.length !== count)
        return { entries, error: `${entries.length} line(s) for ${count} ref(s)`, countOnly: true };
    return { entries, auto: false };
}

export function formatRefSpec(entries) {
    return entries.map((s) => s.toFixed(2)).join("\n");
}

// Mirrors h3_studio.py parse_video_ranges.  entries[i] is null (whole clip) or
// {start, end} in seconds; end = 0 means the clip end.  A single 'start' is
// accepted too.  Missing lines pad with null; extra lines are ignored.
export function parseVideoRanges(text, count) {
    const n = Math.max(0, Number(count) || 0);
    const lines = specLines(text).slice(0, n);
    while (lines.length < n) lines.push("-");
    const entries = [];
    for (let i = 0; i < lines.length; i++) {
        const raw = lines[i];
        if (raw === "-" || raw === "none") { entries.push(null); continue; }
        const parts = raw.split(",").map((p) => p.trim());
        if (parts.length < 1 || parts.length > 2 || parts[0] === "")
            return { entries, error: `video range line ${i + 1}: use 'start, end', 'start' or '-'` };
        const start = Number(parts[0]);
        const end = (parts.length === 2 && parts[1] !== "") ? Number(parts[1]) : 0;
        if (!Number.isFinite(start) || !Number.isFinite(end))
            return { entries, error: `video range line ${i + 1}: numbers required` };
        if (start < 0 || end < 0)
            return { entries, error: `video range line ${i + 1}: cannot be negative` };
        if (end > 0 && end <= start)
            return { entries, error: `video range line ${i + 1}: end must be after start` };
        entries.push({ start, end });
    }
    return { entries };
}

export function formatVideoRanges(entries) {
    return (entries || []).map((r) => {
        if (!r) return "-";
        const start = Number(r.start) || 0;
        const end = Number(r.end) || 0;
        return `${start.toFixed(2)}, ${end.toFixed(2)}`;
    }).join("\n");
}

// Mirrors h3_studio.py parse_video_scales.  entries[i] is null (default
// core/MP-cap sizing), {mode:"target"} (match generation canvas area), or
// {mode:"scale", scale}.  Values are '-'/'default', 'auto'/'target', or a
// linear multiplier 0.25-2.0 (optional trailing x).
export const REF_VIDEO_SCALE_MIN = 0.25;
export const REF_VIDEO_SCALE_MAX = 2.0;
export function parseVideoScales(text, count) {
    const n = Math.max(0, Number(count) || 0);
    const lines = specLines(text).slice(0, n);
    while (lines.length < n) lines.push("-");
    const entries = [];
    for (let i = 0; i < lines.length; i++) {
        const raw = lines[i];
        const low = raw.toLowerCase();
        if (low === "" || low === "-" || low === "none" || low === "default") {
            entries.push(null);
            continue;
        }
        if (["auto", "target", "match target", "target canvas", "match"].includes(low)) {
            entries.push({ mode: "target" });
            continue;
        }
        const num = Number(low.endsWith("x") ? low.slice(0, -1) : low);
        if (!Number.isFinite(num))
            return { entries, error: `video size line ${i + 1}: use '-', 'auto'/'target', or a multiplier ${REF_VIDEO_SCALE_MIN}-${REF_VIDEO_SCALE_MAX}` };
        if (num < REF_VIDEO_SCALE_MIN || num > REF_VIDEO_SCALE_MAX)
            return { entries, error: `video size line ${i + 1}: multiplier must be ${REF_VIDEO_SCALE_MIN}-${REF_VIDEO_SCALE_MAX}` };
        entries.push({ mode: "scale", scale: num });
    }
    return { entries };
}

export function formatVideoScales(entries) {
    return (entries || []).map((s) => {
        if (!s) return "-";
        if (s.mode === "target") return "auto";
        const v = Number(s.scale);
        return String(Number((Number.isFinite(v) ? v : 1).toFixed(2)));
    }).join("\n");
}

// Mirrors h3_studio.py ref_video_canvas (32px grid, Python banker's rounding).
export function refVideoCanvasEstimate(vw, vh, opts = {}) {
    const C = 32;
    // Python's round() is ties-to-even (NOT roundHalfEven's half-up helper).
    const rEven = (x) => {
        const f = Math.floor(x), d = x - f;
        return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
    };
    const r32 = (v) => Math.min(16384, Math.max(C, rEven(v / C) * C));
    vw = Math.max(1, Number(vw) || 1);
    vh = Math.max(1, Number(vh) || 1);
    const mp = Math.max(0, Number(opts.megapixels) || 0);
    let cw, ch;
    if (mp > 0) {
        const s = Math.min(1, Math.sqrt((mp * 1_000_000) / (vw * vh)));
        cw = r32(vw * s); ch = r32(vh * s);
    } else {
        const ratio = vw / vh;
        let nw, nh;
        if (ratio >= 1) { nw = 768 * ratio; nh = 768; }
        else { nw = 768; nh = 768 / ratio; }
        if (nw * nh > 768 * 1344) {
            const s = Math.sqrt((768 * 1344) / (nw * nh));
            nw *= s; nh *= s;
        }
        cw = Math.max(C, rEven(nw / C) * C);
        ch = Math.max(C, rEven(nh / C) * C);
        if (vw * vh < cw * ch) { cw = r32(vw); ch = r32(vh); }
    }
    const baseW = cw, baseH = ch;
    const spec = opts.spec || null;
    let factor = 1;
    const tw = Number(opts.targetW) || 0, th = Number(opts.targetH) || 0;
    if (spec?.mode === "target" && tw > 0 && th > 0 && cw > 0 && ch > 0)
        factor = Math.sqrt((tw * th) / (cw * ch));
    else if (spec?.mode === "scale")
        factor = Number(spec.scale) || 1;
    factor = Math.min(REF_VIDEO_SCALE_MAX, Math.max(REF_VIDEO_SCALE_MIN, factor));
    if (Math.abs(factor - 1) > 1e-9) {
        cw = r32(cw * factor); ch = r32(ch * factor);
    }
    return { w: Math.min(16384, cw), h: Math.min(16384, ch), factor, baseW, baseH };
}

// Mirrors h3_studio.py parse_sound_anchors. Returns valid anchor records with
// line numbers and a fractional timeline position; invalid lines are skipped
// (the backend reports them as errors on run).
export function parseSoundAnchors(spec, frameCount) {
    const out = [];
    const lines = String(spec ?? "").split(/\r?\n/);
    const frames = Math.max(2, Number(frameCount) || 1);
    lines.forEach((raw, i) => {
        const line = raw.trim();
        if (!line || line.startsWith("#")) return;
        const parts = line.split(",");
        if (parts.length < 2 || !parts[parts.length - 1].trim()) return;
        const pos = Number(parts[0].trim());
        if (!Number.isFinite(pos)) return;
        let strength = 1.0, rest = parts.slice(1);
        if (parts.length > 2) {
            const second = parts[1].trim();
            if (second !== "" && Number.isFinite(Number(second))) {
                strength = Number(second);
                rest = parts.slice(2);
            }
        }
        if (!Number.isFinite(strength) || !(strength > 0 && strength <= 1)) return;
        const file = rest.join(",").trim();
        if (!file) return;
        const x = pos <= 1.0 ? pos * (frames - 1) : pos;
        const index = Math.min(Math.max(roundHalfEven(x), 0), frames - 1);
        out.push({ index, frac: index / (frames - 1), strength, file, line: i + 1 });
    });
    return out.sort((a, b) => a.index - b.index);
}
