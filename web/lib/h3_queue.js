// Pure helpers for the editor's Stop button (no DOM / no ComfyUI imports).
//
// ComfyUI's GET /queue returns raw tuples:
//   { queue_running: [[number, prompt_id, prompt, extra_data, outputs, ...]],
//     queue_pending: [...] }
// The frontend API wrapper may normalize those to { Running, Pending } with
// objects ({ id, prompt, ... }). Both shapes are accepted here.

const pidOf = (e) => {
    if (Array.isArray(e)) return e[1] ?? null;
    if (!e || typeof e !== "object") return null;
    return e.prompt_id ?? e.id ?? null;
};

const promptOf = (e) => {
    if (Array.isArray(e)) return e[2] ?? null;
    if (!e || typeof e !== "object") return null;
    return e.prompt ?? null;
};

// Find the running / pending prompt ids belonging to this editor node:
// - any id matching the tracked promptId, OR
// - any entry whose API prompt contains this node id running the H3 node
//   class (catches jobs queued before execution_start delivered a prompt id,
//   and jobs queued from ComfyUI's own Queue button).
export function stopTargetsFromQueue(queueInfo, opts = {}) {
    const q = queueInfo || {};
    const runningList = q.queue_running || q.Running || [];
    const pendingList = q.queue_pending || q.Pending || [];
    const nodeId = opts.nodeId != null ? String(opts.nodeId) : "";
    const nodeName = String(opts.nodeName || "H3DirectorPlus");
    const trackedPid = opts.promptId != null ? opts.promptId : null;
    const isMine = (e) => {
        const pid = pidOf(e);
        if (trackedPid != null && pid === trackedPid) return true;
        const prompt = promptOf(e);
        if (!nodeId || !prompt || typeof prompt !== "object") return false;
        return prompt[nodeId]?.class_type === nodeName;
    };
    const ids = (list) => {
        const out = [];
        const seen = new Set();
        for (const e of (Array.isArray(list) ? list : [])) {
            if (!isMine(e)) continue;
            const pid = pidOf(e);
            if (!pid || seen.has(pid)) continue;
            seen.add(pid);
            out.push(pid);
        }
        return out;
    };
    return { running: ids(runningList), pending: ids(pendingList) };
}
