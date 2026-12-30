// Pure reconciliation of parsed timed_text entries with prompt-clip metadata.
//
// timed_text carries only position + text; channel / lane / link identity lives
// in state.beats and node.properties.h3_timeline (beats + beatClips). Duration
// changes (auto length, result refresh) re-round fractional positions against
// the new frame count, so exact frac equality is not guaranteed. Match by
// identity signals from strongest to weakest and always carry the old channel
// (plus refLink inference) onto the surviving clip.

function beatChannel(beat, beatClips) {
    if (!beat) return "video";
    if (beat.channel === "ref") return "ref";
    const meta = beat.id && beatClips ? beatClips[beat.id] : null;
    if (meta && typeof meta.refLink === "string") return "ref";
    return "video";
}

export function reconcileTimedBeats(entries, oldBeats, savedBeats, beatClips, newId) {
    const old = Array.isArray(oldBeats) ? oldBeats : [];
    const saved = (Array.isArray(savedBeats) ? savedBeats : []).filter(Boolean);
    const usedOld = new Set();
    const usedSaved = new Set();
    const out = new Array(entries.length).fill(null);
    const sameText = (a, b) => String(a ?? "") === String(b ?? "");
    const hasText = (b) => String(b?.text ?? "").trim() !== "";
    const fracOf = (b) => Number(b?.frac) || 0;

    const adopt = (e, i, list, k, used, isOld) => {
        const src = list[k];
        used.add(k);
        const id = src.id ? String(src.id) : newId();
        out[i] = { ...e, id, channel: beatChannel(src, beatClips) };
    };

    const findNearest = (list, used, e, pred) => {
        let best = -1, bestD = Infinity;
        for (let k = 0; k < list.length; k++) {
            if (used.has(k)) continue;
            const b = list[k];
            if (!b || !pred(b)) continue;
            const d = Math.abs(fracOf(b) - e.frac);
            if (d < bestD - 1e-12) { best = k; bestD = d; }
        }
        return best;
    };

    // Pass 1: exact position + text (unchanged timeline / normal reload).
    for (let i = 0; i < entries.length; i++) {
        const e = entries[i];
        const match = (b) => Math.abs(fracOf(b) - e.frac) < 1e-6 && sameText(b.text, e.text);
        let k = findNearest(old, usedOld, e, match);
        if (k >= 0) { adopt(e, i, old, k, usedOld, true); continue; }
        k = findNearest(saved, usedSaved, e, match);
        if (k >= 0) { adopt(e, i, saved, k, usedSaved, false); continue; }
    }
    // Pass 2: same non-empty text at a shifted position. Auto length and result
    // refreshes re-snap frame fractions, so text is the stable identifier.
    for (let i = 0; i < entries.length; i++) {
        if (out[i]) continue;
        const e = entries[i];
        const match = (b) => hasText(b) && hasText(e) && sameText(b.text, e.text);
        let k = findNearest(old, usedOld, e, match);
        if (k >= 0) { adopt(e, i, old, k, usedOld, true); continue; }
        k = findNearest(saved, usedSaved, e, match);
        if (k >= 0) { adopt(e, i, saved, k, usedSaved, false); continue; }
    }
    // Pass 3: raw text was edited at the same time. Pair remaining non-empty
    // clips by nearest time so channel / ref lane survives the text edit.
    for (let i = 0; i < entries.length; i++) {
        if (out[i]) continue;
        const e = entries[i];
        const match = (b) => hasText(b) && hasText(e);
        let k = findNearest(old, usedOld, e, match);
        if (k >= 0) { adopt(e, i, old, k, usedOld, true); continue; }
        k = findNearest(saved, usedSaved, e, match);
        if (k >= 0) { adopt(e, i, saved, k, usedSaved, false); continue; }
        out[i] = { ...e, id: newId(), channel: "video" };
    }

    // Blank drafts never appear in timed_text; keep them by id from live state
    // first, then from the saved property list (workflow reload).
    const drafts = new Map();
    const clampFrac = (v) => Math.min(1, Math.max(0, Number(v) || 0));
    for (let k = 0; k < old.length; k++) {
        const b = old[k];
        if (!b || usedOld.has(k) || String(b.text || "").trim()) continue;
        const id = b.id ? String(b.id) : newId();
        drafts.set(id, { id, frac: clampFrac(b.frac), text: "",
            channel: beatChannel(b, beatClips) });
    }
    for (let k = 0; k < saved.length; k++) {
        const b = saved[k];
        if (!b || usedSaved.has(k) || String(b.text || "").trim()) continue;
        const id = b.id ? String(b.id) : newId();
        if (!drafts.has(id))
            drafts.set(id, { id, frac: clampFrac(b.frac), text: "",
                channel: beatChannel(b, beatClips) });
    }
    return [...out, ...drafts.values()].sort((a, b) => fracOf(a) - fracOf(b));
}
