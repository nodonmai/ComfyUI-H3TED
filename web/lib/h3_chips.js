// Pure chip-store helpers shared by the timeline UI and tests.
//
// Historically an image used as a FRAMES hard frame and the same image used as
// a whole-clip reference produced different default chip ids
// (image:waypoint:<file>, image:first:<file>, image:ref:<file>, ...). That made
// the same raw asset look like several chips and forced "Duplicate Chip" just
// to use one file in more than one role. All default image placements now
// share one role-free chip id per file: image:<file>. Custom duplicates
// (image:waypoint:<file>#suffix) stay separate so a deliberately different
// prompt template is preserved.

export const IMAGE_CHIP_KINDS = ["image", "waypoint", "first", "last", "ref"];
const LEGACY_IMAGE_KINDS = ["waypoint", "first", "last", "ref"];

export function isImageChipKind(kind) {
    return IMAGE_CHIP_KINDS.includes(String(kind || ""));
}

export function isImageChipDef(def) {
    return !!def && isImageChipKind(def.kind);
}

export function canonicalImageChipId(file) {
    return `image:${String(file || "")}`;
}

export function legacyImageChipId(kind, file) {
    return `image:${kind}:${String(file || "")}`;
}

function nonEmpty(v) {
    return String(v == null ? "" : v).trim();
}

// Mutates a chip store in place ({defs, assign, refAssign}). Idempotent.
export function migrateImageChipStore(store) {
    if (!store || typeof store !== "object") return false;
    if (!store.defs || typeof store.defs !== "object") store.defs = {};
    if (!store.assign || typeof store.assign !== "object") store.assign = {};
    if (!store.refAssign || typeof store.refAssign !== "object") store.refAssign = {};
    const defs = store.defs;
    let changed = false;

    const parseLegacyId = (id) => {
        if (typeof id !== "string" || !id.startsWith("image:")) return null;
        for (const kind of LEGACY_IMAGE_KINDS) {
            const prefix = `image:${kind}:`;
            if (!id.startsWith(prefix)) continue;
            const file = id.slice(prefix.length);
            if (!file) return null;
            const d = defs[id];
            // a custom duplicate id (image:waypoint:<file>#copy) carries the
            // ORIGINAL def.file, so suffix mismatch means "not a default id".
            if (d && d.file && String(d.file) !== file) return null;
            return { kind, file };
        }
        return null;
    };

    const files = new Set();
    for (const [id, def] of Object.entries(defs)) {
        if (!def || !def.file || !isImageChipKind(def.kind)) continue;
        files.add(String(def.file));
    }
    for (const map of [store.assign, store.refAssign]) {
        for (const id of new Set(Object.values(map))) {
            const pd = parseLegacyId(id);
            if (pd) files.add(pd.file);
        }
    }

    for (const file of files) {
        const canonicalId = canonicalImageChipId(file);
        const roleIds = LEGACY_IMAGE_KINDS.map((k) => legacyImageChipId(k, file));
        const canonicalExisting = defs[canonicalId] || null;
        const legacy = roleIds.map((id) => ({ id, def: defs[id] })).filter((x) => x.def);

        let mapsUseLegacy = false;
        for (const map of [store.assign, store.refAssign])
            for (const v of Object.values(map)) if (roleIds.includes(v)) { mapsUseLegacy = true; break; }

        if (!canonicalExisting && !legacy.length && !mapsUseLegacy) continue;

        const present = [
            ...(canonicalExisting ? [{ id: canonicalId, def: canonicalExisting }] : []),
            ...legacy,
        ];
        const chosen = present[0]?.def || { file, kind: "image" };
        const mergedName = present.map((x) => nonEmpty(x.def.name)).find(Boolean) || "";
        const mergedPrompt = present.map((x) => nonEmpty(x.def.prompt)).find(Boolean) || "";
        const mergedStrength = Number.isFinite(Number(chosen.strength)) ? Number(chosen.strength) : 1;

        const remap = new Map();
        remap.set(canonicalId, canonicalId);
        let copyIdx = 0;
        for (const x of legacy) {
            const dName = nonEmpty(x.def.name);
            const dPrompt = nonEmpty(x.def.prompt);
            const distinct = (dPrompt && dPrompt !== mergedPrompt)
                || (dName && dName !== mergedName);
            if (distinct) {
                let newId;
                do { newId = `${canonicalId}#copy${++copyIdx}`; } while (defs[newId]);
                const copy = { ...x.def, id: newId, kind: "image", file,
                    name: dName || `${mergedName || file} copy` };
                defs[newId] = copy;
                delete defs[x.id];
                remap.set(x.id, newId);
                changed = true;
            } else {
                delete defs[x.id];
                remap.set(x.id, canonicalId);
                changed = true;
            }
        }
        for (const id of roleIds) if (!remap.has(id)) remap.set(id, canonicalId);

        const next = {
            ...(canonicalExisting || chosen),
            id: canonicalId, kind: "image", file,
            name: mergedName, prompt: mergedPrompt, strength: mergedStrength,
        };
        if (!canonicalExisting) {
            defs[canonicalId] = next;
            changed = true;
        } else {
            const cur = defs[canonicalId];
            for (const [k, v] of Object.entries(next)) {
                if (cur[k] !== v) { cur[k] = v; changed = true; }
            }
        }

        for (const map of [store.assign, store.refAssign]) {
            for (const [key, val] of Object.entries(map)) {
                if (remap.has(val) && remap.get(val) !== val) {
                    map[key] = remap.get(val);
                    changed = true;
                }
            }
        }
    }
    return changed;
}
