// Deterministic MiniMax H3 motion-transfer prompt helpers (no LLM).
//
// Structure mirrors the Motion Transfer v2 workflow's `motion_transfer:` format:
//   motion_transfer:
//   subject_definitions:
//   summary:
//   retention_analysis:
//   detailed_description:
//   [optional] overall_soundscape:
//   [optional] non_diegetic_music:
//
// The v2 workflow's prompt assembler deliberately emits NO audio sections for
// motion_transfer; the builder defaults to that shape and can include the two
// optional audio sections when asked.  Lint validates required section order,
// subject/video/picture tokens and the retention variant.

export const MT_SECTIONS = [
    "subject_definitions", "summary", "retention_analysis", "detailed_description",
    "overall_soundscape", "non_diegetic_music",
];
export const MT_REQUIRED_SECTIONS = [
    "subject_definitions", "summary", "retention_analysis", "detailed_description",
];
export const MT_OPTIONAL_AUDIO_SECTIONS = ["overall_soundscape", "non_diegetic_music"];
export const MT_VARIANTS = ["keep_scene", "motion_only"];

const uniqueNums = (arr) => [...new Set((arr || []).map(Number)
    .filter((n) => Number.isInteger(n) && n >= 1))];

function normalizeGuide(guideIndex, videoCount) {
    let g = Number(guideIndex);
    if (!Number.isInteger(g) || g < 1) g = 1;
    if (videoCount > 0 && g > videoCount) g = videoCount;
    return g;
}

// Build a ready-to-edit deterministic prompt.  `pictureNums` are the actual
// attached reference <Picture N> numbers (they include keyframe numbering in
// H3, so never assume 1..n).  `subjectGroups` optionally groups multiple
// pictures of the same subject: [[4, 5], [7]].
export function buildMotionTransferTemplate(opts = {}) {
    const variant = opts.variant === "motion_only" ? "motion_only" : "keep_scene";
    const pics = uniqueNums(opts.pictureNums);
    const groups = Array.isArray(opts.subjectGroups) && opts.subjectGroups.length
        ? opts.subjectGroups.map((g) => (Array.isArray(g) ? g : [g])
            .map(Number).filter((n) => Number.isInteger(n) && n >= 1))
            .filter((g) => g.length)
        : (pics.length ? pics.map((p) => [p]) : [[1]]);
    const videoCount = Math.max(0, Number(opts.videoCount) || 0);
    const guide = normalizeGuide(opts.guideIndex, videoCount);
    const guideTok = `<Video ${guide}>`;
    const includeAudio = !!opts.includeAudioSections;
    const lines = [];

    lines.push("motion_transfer:");
    lines.push("subject_definitions:");
    groups.forEach((g, i) => {
        const toks = g.map((n) => `<Picture ${n}>`).join(", ");
        lines.push(`<Subject ${i + 1}> is the subject shown in ${toks}.`);
    });
    lines.push(`${guideTok} is the source video to edit.`);

    lines.push("");
    lines.push("summary:");
    const subjectCount = groups.length;
    if (variant === "motion_only") {
        lines.push(`[video editing] <Subject 1> transfers onto the foreground moving subject in ${guideTok}, preserving reference anatomy and copying ONLY the guide's motion, timing, orientation and camera movement while replacing the guide's scene, background, lighting and props with the reference/requested scene.`);
        for (let k = 2; k <= subjectCount; k++)
            lines.push(`<Subject ${k}> transfers onto the next distinct moving subject in ${guideTok} under the same motion-only rule.`);
    } else {
        lines.push(`[video editing] <Subject 1> replaces the foreground moving subject in ${guideTok}, preserving reference anatomy and the guide's motion and camera while keeping as much of ${guideTok}'s scene, background, lighting and non-subject objects as possible.`);
        for (let k = 2; k <= subjectCount; k++)
            lines.push(`<Subject ${k}> replaces the next distinct moving subject in ${guideTok}.`);
    }

    lines.push("");
    lines.push("retention_analysis:");
    for (let k = 1; k <= subjectCount; k++) lines.push(`<Subject ${k}>: attribute_transfer`);
    lines.push(`${guideTok}: ${variant === "motion_only" ? "motion_and_camera_only" : "partially_preserved"}`);

    lines.push("");
    lines.push("detailed_description:");
    lines.push(`[Shot 1] <Subject 1> follows ${guideTok}'s observed motion, timing, orientation and camera movement`
        + (subjectCount > 1 ? " while each <Subject k> follows its mapped guide subject in chronological order" : "")
        + (opts.direction ? `; ${String(opts.direction).trim().replace(/[.\s]+$/, "")}` : ""));

    if (includeAudio) {
        lines.push("");
        lines.push("overall_soundscape:");
        lines.push(String(opts.soundscape ?? "None").trim() || "None");
        lines.push("");
        lines.push("non_diegetic_music:");
        lines.push(String(opts.music ?? "None").trim() || "None");
    }
    return lines.join("\n");
}

// Parse top-level `name:` headings and their bodies.  Only lines that consist
// solely of `lower_snake_name:` count as headings, so prose colons inside a
// section never split it.
export function parseMotionTransferSections(text) {
    const raw = String(text ?? "").replace(/\r\n?/g, "\n");
    const lines = raw.split("\n");
    let firstNonEmpty = -1;
    for (let i = 0; i < lines.length; i++) {
        if (lines[i].trim()) { firstNonEmpty = i; break; }
    }
    const headerOk = firstNonEmpty >= 0 && lines[firstNonEmpty].trim() === "motion_transfer:";
    const headings = [];
    const prefixLines = [];
    let cur = null;
    const pushBody = () => { if (cur) cur.body = cur.lines.join("\n").trim(); };
    for (let i = 0; i < lines.length; i++) {
        const t = lines[i].trim();
        const m = /^([a-z][a-z0-9_]*):$/.exec(t);
        if (m && m[1] !== "motion_transfer") {
            pushBody();
            cur = { name: m[1], line: i + 1, lines: [], body: "" };
            headings.push(cur);
        } else if (cur) {
            cur.lines.push(lines[i]);
        } else if (i !== firstNonEmpty) {
            prefixLines.push(lines[i]);
        }
    }
    pushBody();
    const byName = {};
    for (const h of headings) if (!(h.name in byName)) byName[h.name] = h;
    return {
        raw, lines, headerOk, headerLine: firstNonEmpty + 1,
        headings, byName, prefix: prefixLines.join("\n").trim(),
    };
}

// Find <Picture N>/<Video N>/<Audio N>/<Subject N> tokens.
export function listMotionTokens(text, kind = null) {
    const out = [];
    const re = /<(Picture|Video|Audio|Subject)\s+([^>]+)>/g;
    let m;
    while ((m = re.exec(String(text ?? "")))) {
        if (kind && m[1] !== kind) continue;
        out.push({ kind: m[1], raw: m[0], value: m[2].trim() });
    }
    return out;
}

// Replace numbered tokens (e.g. <Video 2>) through a mapper.  mapper(oldN)
// returns: a positive number -> replace, null -> removed placeholder `<?>`,
// undefined -> leave unchanged.  Returns {text, count}.
export function replaceNumberedTokens(text, kind, mapper) {
    const src = String(text ?? "");
    let count = 0;
    const esc = String(kind).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(`<${esc}\\s+(\\d+)>`, "g");
    const out = src.replace(re, (m, ns) => {
        const oldN = parseInt(ns, 10);
        const mapped = mapper(oldN);
        if (mapped === undefined) return m;
        count++;
        if (mapped == null) return `<${kind} ?>`;
        return `<${kind} ${mapped}>`;
    });
    return { text: out, count };
}

const issue = (severity, code, message) => ({ severity, code, message });

export function lintMotionTransferPrompt(text, ctx = {}) {
    const issues = [];
    const add = (severity, code, message) => issues.push(issue(severity, code, message));
    const src = String(text ?? "").trim();
    if (!src) {
        add("error", "empty", "prompt is empty - build a motion_transfer template or paste one");
        return { ok: false, issues };
    }
    const parsed = parseMotionTransferSections(text);
    if (!parsed.headerOk) {
        add("error", "header",
            "prompt must start with the literal line 'motion_transfer:' (plain text, no markdown)");
    }
    if (parsed.prefix) {
        add("warn", "preamble",
            "text appears before the first motion_transfer section heading; move it inside a section");
    }
    const videoCount = Number.isFinite(Number(ctx.videoCount)) ? Math.max(0, Number(ctx.videoCount)) : null;
    const guide = normalizeGuide(ctx.guideIndex, videoCount || 0);
    const guideTok = `<Video ${guide}>`;
    const variant = ctx.variant === "motion_only" ? "motion_only"
        : ctx.variant === "keep_scene" ? "keep_scene" : null;
    const pictureNumsKnown = Array.isArray(ctx.pictureNums);
    const pictureNums = new Set(uniqueNums(ctx.pictureNums));
    const audioCount = Number.isFinite(Number(ctx.audioCount)) ? Math.max(0, Number(ctx.audioCount)) : null;

    // Section presence / duplicates / order.
    const seen = {};
    const orderIdx = [];
    for (const h of parsed.headings) {
        if (!MT_SECTIONS.includes(h.name)) {
            add("error", "unknown_section", `unknown section '${h.name}:' (line ${h.line})`);
            continue;
        }
        if (seen[h.name]) {
            add("error", "duplicate_section", `section '${h.name}:' appears more than once (line ${h.line})`);
        } else {
            seen[h.name] = h;
            orderIdx.push({ name: h.name, idx: MT_SECTIONS.indexOf(h.name), line: h.line });
        }
    }
    for (let i = 1; i < orderIdx.length; i++) {
        if (orderIdx[i].idx < orderIdx[i - 1].idx) {
            add("error", "section_order",
                `section '${orderIdx[i].name}:' is out of order; expected order: `
                + MT_SECTIONS.join(" -> "));
            break;
        }
    }
    for (const name of MT_REQUIRED_SECTIONS) {
        if (!seen[name]) add("error", "missing_section", `missing required section '${name}:'`);
        else if (!seen[name].body) add("error", "empty_section", `section '${name}:' is empty`);
    }
    const hasS = !!seen.overall_soundscape, hasM = !!seen.non_diegetic_music;
    if (hasS !== hasM) {
        add("warn", "audio_pair",
            "overall_soundscape and non_diegetic_music are normally omitted together or included together");
    }

    const defBody = seen.subject_definitions?.body || "";
    const sumBody = seen.summary?.body || "";
    const retBody = seen.retention_analysis?.body || "";
    const detBody = seen.detailed_description?.body || "";

    // Defined subjects come from lines starting with <Subject k> in subject_definitions.
    const definedSubjects = new Set();
    for (const rawLine of defBody.split("\n")) {
        const m = /^\s*<Subject\s+(\d+)>/.exec(rawLine);
        if (m) definedSubjects.add(parseInt(m[1], 10));
    }
    if (defBody && !definedSubjects.size) {
        add("error", "no_subject_definition",
            "subject_definitions needs at least one line starting with '<Subject k> ...'");
    }
    if (definedSubjects.size) {
        const maxS = Math.max(...definedSubjects);
        const missing = [];
        for (let k = 1; k <= maxS; k++) if (!definedSubjects.has(k)) missing.push(k);
        if (missing.length) {
            add("warn", "subject_numbering",
                `subject numbering has gaps (missing <Subject ${missing.join(", <Subject ")}>)`);
        }
    }

    // Summary convention.
    if (sumBody && !/^\s*\[video editing\]/i.test(sumBody)) {
        add("warn", "summary_prefix",
            "summary conventionally starts with '[video editing]' for motion_transfer prompts");
    }

    // Retention analysis: one line per defined subject + guide line.
    if (retBody && definedSubjects.size) {
        for (const k of [...definedSubjects].sort((a, b) => a - b)) {
            const re = new RegExp(`^\\s*<Subject\\s+${k}>\\s*:\\s*(\\S+)`, "m");
            const m = re.exec(retBody);
            if (!m) add("warn", "retention_subject",
                `retention_analysis is missing a line for <Subject ${k}>`);
            else if (m[1].replace(/[.\s]+$/, "") !== "attribute_transfer") {
                add("warn", "retention_value",
                    `<Subject ${k}> retention is '${m[1]}'; the motion_transfer convention is 'attribute_transfer'`);
            }
        }
    }
    if (retBody) {
        const gm = new RegExp(`^\\s*<Video\\s+${guide}>\\s*:\\s*(\\S+)`, "m").exec(retBody);
        if (!gm) {
            add("warn", "retention_guide",
                `retention_analysis is missing '${guideTok}: partially_preserved' (keep guide scene) or '${guideTok}: motion_and_camera_only' (motion only)`);
        } else {
            const val = gm[1].replace(/[.\s]+$/, "");
            const want = variant === "motion_only" ? "motion_and_camera_only"
                : variant === "keep_scene" ? "partially_preserved" : null;
            if (want && val !== want) {
                add("warn", "retention_variant",
                    `${guideTok} retention is '${val}' but the selected variant expects '${want}'`);
            } else if (!["partially_preserved", "motion_and_camera_only"].includes(val)) {
                add("warn", "retention_guide_value",
                    `${guideTok} retention should be 'partially_preserved' or 'motion_and_camera_only'`);
            }
        }
    }

    // Token validation over the whole prompt.
    const allTokens = listMotionTokens(src);
    if (allTokens.some((t) => /[?]/.test(t.value))) {
        const bad = allTokens.filter((t) => /[?]/.test(t.value)).map((t) => t.raw);
        add("error", "placeholder_token",
            `unresolved citation placeholder(s): ${[...new Set(bad)].join(", ")} - choose a real reference or remove the citation`);
    }
    const subjectTokens = allTokens.filter((t) => t.kind === "Subject" && /^\d+$/.test(t.value));
    const usedSubjects = new Set(subjectTokens.map((t) => parseInt(t.value, 10)));
    for (const k of [...usedSubjects].sort((a, b) => a - b)) {
        if (!definedSubjects.has(k))
            add("error", "unknown_subject", `<Subject ${k}> is used but not defined in subject_definitions`);
    }
    if (definedSubjects.size) {
        for (const k of [...definedSubjects].sort((a, b) => a - b)) {
            if (!usedSubjects.has(k))
                add("warn", "unused_subject", `<Subject ${k}> is defined but never referenced outside its definition`);
        }
    }

    const picTokens = allTokens.filter((t) => t.kind === "Picture" && /^\d+$/.test(t.value));
    const defPics = new Set(listMotionTokens(defBody, "Picture")
        .filter((t) => /^\d+$/.test(t.value)).map((t) => parseInt(t.value, 10)));
    if (pictureNumsKnown) {
        for (const t of picTokens) {
            const n = parseInt(t.value, 10);
            if (!pictureNums.has(n))
                add("error", "unknown_picture",
                    `<Picture ${n}> does not match any attached reference image (attached: ${pictureNums.size ? [...pictureNums].sort((a, b) => a - b).map((x) => `<Picture ${x}>`).join(", ") : "none"})`);
        }
        for (const n of [...pictureNums].sort((a, b) => a - b)) {
            if (!defPics.has(n))
                add("warn", "unused_picture",
                    `attached <Picture ${n}> is not mapped in subject_definitions`);
        }
        if (!pictureNums.size) {
            add("error", "no_picture_reference",
                "no reference image is attached; motion_transfer needs at least one <Picture N> subject reference (use the REFERENCES lane / reference images)");
        }
    }
    for (const rawLine of defBody.split("\n")) {
        if (/^\s*<Subject\s+\d+>/.test(rawLine) && !/<Picture\s+\d+>/.test(rawLine)) {
            add("warn", "subject_without_picture",
                "a <Subject k> definition line has no <Picture N> reference");
        }
    }

    const vidTokens = allTokens.filter((t) => t.kind === "Video" && /^\d+$/.test(t.value));
    if (videoCount !== null && videoCount <= 0) {
        add("error", "no_video_reference",
            "no reference video is attached; motion_transfer needs a <Video N> guide in the V2V & Motion Transfer section");
    }
    for (const t of vidTokens) {
        const n = parseInt(t.value, 10);
        if (videoCount !== null && (n < 1 || n > videoCount))
            add("error", "unknown_video",
                `<Video ${n}> does not match an attached reference video (attached: ${videoCount ? 1 + ".." + videoCount : "none"})`);
    }
    if (videoCount === null || videoCount > 0) {
        const tokensAll = vidTokens.map((t) => parseInt(t.value, 10));
        if (!tokensAll.includes(guide)) {
            add("error", "missing_guide",
                `selected guide ${guideTok} never appears in the prompt (it belongs in subject_definitions and summary)`);
        }
        if (!listMotionTokens(defBody, "Video").some((t) => /^\d+$/.test(t.value) && parseInt(t.value, 10) === guide)) {
            add("warn", "guide_definition",
                `subject_definitions should include '${guideTok} is the source video to edit.'`);
        }
        const otherGuides = [...new Set(vidTokens.map((t) => parseInt(t.value, 10)).filter((n) => n !== guide))];
        if (otherGuides.length) {
            add("warn", "non_guide_video",
                `prompt also cites <Video ${otherGuides.join(">, <Video ")}>; the selected motion guide is ${guideTok}`);
        }
    }
    const audioTokens = allTokens.filter((t) => t.kind === "Audio" && /^\d+$/.test(t.value));
    if (audioCount !== null) {
        for (const t of audioTokens) {
            const n = parseInt(t.value, 10);
            if (n < 1 || n > audioCount)
                add("error", "unknown_audio",
                    `<Audio ${n}> does not match an attached/available audio reference (available: ${audioCount})`);
        }
    }

    // The v2 workflow's format ends without a trailing period (it appends the
    // protection tail at the very end).
    const lastLine = src.split("\n").map((l) => l.trim()).filter(Boolean).pop() || "";
    if (lastLine.endsWith(".")) {
        add("warn", "trailing_period",
            "prompt ends with a trailing period; motion_transfer prompts conventionally end without one");
    }

    return { ok: !issues.some((x) => x.severity === "error"), issues };
}
