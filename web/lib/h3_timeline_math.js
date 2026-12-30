// Pure timeline coordinate + zoom-window math shared by the NLE renderer and tests.
// A view is { zoom >= 1, start in [0, 1-1/zoom] }; T carries x0/x1 (pixels) and
// optional f0/f1 (visible clip fractions). Keep this module DOM-free.

export const NLE_ZOOM_MAX = 8;

export function clampTimelineView(zoom, start, maxZoom = NLE_ZOOM_MAX) {
    const z = Math.min(maxZoom, Math.max(1, Number(zoom) || 1));
    const span = 1 / z;
    const s = z <= 1.0001 ? 0 : Math.min(1 - span, Math.max(0, Number(start) || 0));
    return { zoom: z, span, start: s, end: s + span };
}

export function timelineSetView(target, zoom, start, maxZoom = NLE_ZOOM_MAX) {
    const v = clampTimelineView(zoom, start, maxZoom);
    target.viewZoom = v.zoom;
    target.viewStart = v.start;
    return v;
}

export function timelineZoomBy(target, factor, anchorFrac, maxZoom = NLE_ZOOM_MAX) {
    const old = clampTimelineView(target.viewZoom, target.viewStart, maxZoom);
    const z = Math.min(maxZoom, Math.max(1, old.zoom * (Number(factor) || 1)));
    let a = anchorFrac != null && Number.isFinite(Number(anchorFrac))
        ? Number(anchorFrac) : old.start + old.span / 2;
    a = Math.min(old.end, Math.max(old.start, a));
    const k = old.span ? (a - old.start) / old.span : 0;
    const span = 1 / z;
    return timelineSetView(target, z, a - k * span, maxZoom);
}

export function fracToX(T, f) {
    const f0 = T.f0 ?? 0, span = ((T.f1 ?? 1) - f0) || 1;
    return T.x0 + ((Number(f) || 0) - f0) / span * (T.x1 - T.x0);
}

export function xToFrac(T, x) {
    const f0 = T.f0 ?? 0, span = ((T.f1 ?? 1) - f0) || 1;
    return Math.min(1, Math.max(0, f0 + (x - T.x0) / Math.max(1, T.x1 - T.x0) * span));
}

export function nleDeltaFrac(T, dx) {
    const f0 = T.f0 ?? 0, span = ((T.f1 ?? 1) - f0) || 1;
    return dx / Math.max(1, T.x1 - T.x0) * span;
}
