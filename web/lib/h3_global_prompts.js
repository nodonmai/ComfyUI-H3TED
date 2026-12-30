// Deterministic Global Prompt guard helpers for MiniMax H3 (no LLM).
//
// H3 has no separate negative-prompt field (cfg 1 / guidance-distilled), but
// MiniMax's own prompt guides write exclusions as plain "No ..." sentences at
// the end of the visual description block, before overall_soundscape and
// non_diegetic_music. Community H3 prompt kits use the same pattern for
// subtitles, logos/watermarks, extra voices and continuity drift. These
// snippets pair a concrete positive target with that explicit guard so they
// can be toggled in/out of the Global Prompt without hand-editing.

export const GLOBAL_PROMPT_HELPERS = [
    {
        id: "no_subtitles",
        label: "No Subtitles",
        title: "dialogue stays audible only as voice - adds the primary guard against subtitles, captions and dialogue text burned into the picture",
        text: "The spoken words are heard only as voice, never as text: no subtitles, captions, translated captions, karaoke text, lower-thirds, or dialogue overlays appear anywhere on screen.",
    },
    {
        id: "no_text",
        label: "No Text / Logos",
        title: "for scenes with no intentional on-screen text: guards against titles, signs, labels, captions, logos, watermarks, stickers and HUD/UI graphics (if a sign is part of the scene, quote it verbatim in the prompt and skip this helper)",
        text: "Only the scene and subjects described in the prompt are visible: no titles, labels, signs, captions, subtitles, logos, watermarks, stickers, UI, HUD, or other added text or graphics appear in the frame.",
    },
    {
        id: "style_lock",
        label: "Style Lock",
        title: "keeps the visual style anchored to <Picture 1> - medium, edge/shape treatment, rendering, texture, palette, shading, character features and background - so the clip does not drift between styles. Change <Picture 1> to another picture number if your style anchor is a different image.",
        text: "Keep the visual style established by <Picture 1> consistent throughout the clip: preserve its medium, edge and shape treatment, rendering, texture, color palette, shading, character features and design, and background style; do not shift to a different visual style.",
    },
    {
        id: "crisp_focus",
        label: "Crisp Focus",
        title: "keeps frames sharply resolved from start to finish - pairs positive detail with a guard against blur, smearing and compressed mush",
        text: "Every frame is crisply focused and sharply resolved: clear eyes and facial features, clean edges, fine surface detail, and steady focus, with no blur, soft-focus smear, ghosting, or mushy compression artifacts.",
    },
    {
        id: "clear_motion",
        label: "Smooth In-betweens",
        title: "smooth motion with readable in-between frames, stable anatomy and intact hands/limbs (guards against strobing, warping and pose jumps)",
        text: "Motion stays smooth, continuous, and coherent with clean readable in-between frames, stable anatomy, and intact hands and limbs; no strobing, smearing, warping, or sudden pose jumps.",
    },
    {
        id: "continuity_lock",
        label: "Continuity Lock",
        title: "locks character face/hair/body/clothing across the whole clip and keeps props, set, lighting and cast count stable",
        text: "Keep every character's face, hairstyle, body proportions, wardrobe, and accessories consistent throughout the clip; keep props, environment, and lighting stable, and do not add extra people, duplicates, or unscripted objects.",
    },
    {
        id: "weight_momentum",
        label: "Weight & Momentum",
        title: "grounds movement in consistent weight, balance, contact and momentum - useful against floating, sliding or shape-melting objects; applies to live action and animation alike",
        text: "Movement follows consistent weight, balance, and momentum: feet stay planted, hands hold and release objects cleanly, objects keep their shape and obey gravity, and contacts and collisions read cleanly.",
    },
    {
        id: "scripted_voices",
        label: "Only Scripted Voices",
        title: "for dialogue shots: keeps extra narration, announcers, crowd chatter and unlisted speakers out of the soundtrack",
        text: "Only the designated speakers deliver the scripted lines; no narrator, announcer, crowd chatter, or unlisted voices speak anywhere in the clip.",
    },
    {
        id: "clean_finish",
        label: "Clean Finish",
        title: "keeps surface detail, color and lighting consistent - guards against beauty filters, plastic smoothing, over-sharpening and abrupt grade shifts",
        text: "Keep surface detail, color, and lighting consistent throughout the clip; no beauty filter, plastic smoothing, over-sharpening, heavy compression, or abrupt color-grade shift.",
    },
];

const helperById = (id) => GLOBAL_PROMPT_HELPERS.find((h) => h.id === id) || null;
export function getGlobalPromptHelper(id) { return helperById(id); }

const normText = (s) => String(s ?? "").replace(/\r\n?/g, "\n");

// First top-level H3 audio field. Guards belong at the end of the visual
// description, before these fields - not after non_diegetic_music.
const AUDIO_FIELD_RE = /(^|\n)[ \t]*(?:overall_soundscape|non_diegetic_music)[ \t]*:/i;

export function hasGlobalHelper(text, id) {
    const h = helperById(id);
    if (!h) return false;
    return normText(text).includes(h.text);
}

export function activeGlobalHelpers(text) {
    const s = normText(text);
    return GLOBAL_PROMPT_HELPERS.filter((h) => s.includes(h.text)).map((h) => h.id);
}

function insertSnippet(text, snippet) {
    const s = normText(text);
    if (!s.trim()) return snippet;
    const m = AUDIO_FIELD_RE.exec(s);
    if (m) {
        const idx = m.index + m[1].length;
        let before = s.slice(0, idx).replace(/[ \t]*\n?[ \t]*$/, "");
        const after = s.slice(idx).replace(/^\n+/, "");
        const body = before.trim() ? before + "\n" : "";
        return body + snippet + "\n\n" + after.replace(/\s+$/, "");
    }
    return s.replace(/\s+$/, "") + "\n\n" + snippet;
}

export function addGlobalHelper(text, id) {
    const h = helperById(id);
    if (!h) return normText(text);
    const s = normText(text);
    if (s.includes(h.text)) return s;
    return insertSnippet(s, h.text);
}

export function removeGlobalHelper(text, id) {
    const h = helperById(id);
    if (!h) return normText(text);
    let s = normText(text);
    if (!s.includes(h.text)) return s;
    s = s.replace(h.text, "");
    s = s.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").replace(/^\s+|\s+$/g, "");
    return s;
}

export function toggleGlobalHelper(text, id) {
    const h = helperById(id);
    if (!h) return { text: normText(text), active: false, changed: false };
    const was = hasGlobalHelper(text, id);
    const next = was ? removeGlobalHelper(text, id) : addGlobalHelper(text, id);
    return { text: next, active: !was, changed: next !== normText(text) };
}

// Lint guards: recognize both our exact snippets and user-written plain-English
// negations within one sentence/clause.
const SUB_WORDS = "(?:subtitles?|captions?|captioning|karaoke(?:\\s+text)?|lower-?thirds?|dialogue\\s+overlays?|closed\\s+captions?)";
const NEG_FIRST = /(?:\b(?:no|without|never|avoid|free\s+of|do\s+not|don't|dont)\b[^.!?\n]{0,140}?\b(?:subtitles?|captions?|captioning|karaoke|lower-?thirds?|dialogue\s+overlays?|closed\s+captions?)\b)/i;
const SUB_FIRST = new RegExp(
    `\\b${SUB_WORDS}\\b[^.!?\\n]{0,80}?\\b(?:absent|hidden|off|not\\s+(?:shown|displayed|burned|rendered|visible)|never\\s+(?:shown|displayed|burned|rendered|visible|appear)|(?:do(?:es)?\\s+not|never)\\s+appear)\\b`, "i");

export function hasSubtitleGuard(text) {
    const s = normText(text);
    if (!s.trim()) return false;
    if (s.includes(helperById("no_subtitles")?.text || "\u0000")) return true;
    if (s.includes(helperById("no_text")?.text || "\u0000")) return true;
    return NEG_FIRST.test(s) || SUB_FIRST.test(s);
}

const TEXT_GUARD_RE = /\b(?:no|without|never|avoid|free\s+of|do\s+not|don't|dont)\b[^.!?\n]{0,140}?\b(?:on-?screen\s+text|added\s+text|titles?|labels?|logos?|watermarks?|stickers?|HUD)\b/i;
export function hasTextGuard(text) {
    const s = normText(text);
    if (!s.trim()) return false;
    if (s.includes(helperById("no_text")?.text || "\u0000")) return true;
    if (s.includes(helperById("no_subtitles")?.text || "\u0000")) return true;
    return SUB_FIRST.test(s) || NEG_FIRST.test(s) || TEXT_GUARD_RE.test(s);
}
