"""Non-destructive image resizing for the timeline editor's keyframe inspector.

POST /h3ted/resize_image
  {"name": "cat.png", "scale": 0.5, "method": "lanczos"}
  or explicit target pixels:
  {"name": "cat.png", "width": 512, "height": 512, "method": "lanczos"}
  -> {"name": "cat_512x512.png", "base": "cat.png",
      "width": 512, "height": 512,
      "source_width": 1024, "source_height": 1024}

GET /h3ted/image_size?name=cat.png
  -> {"width": 1024, "height": 1048}
  (true, EXIF-transposed size; previews cap display copies at 2048px)

The resized copy lands NEXT TO the source file (input, output or temp, following
the same "name [output]" annotation the keyframe/reference widgets already use),
named "<original stem>_<w>x<h><ext>". The source is never modified.

Re-resizing starts from the ORIGINAL base file whenever a "<stem>_<w>x<h><ext>"
sibling exists, so changing 0.5x -> 0.75x replaces the derived copy instead of
compounding two downscales. Deleting the browser's widget reference is enough to
revert; the original still exists.

Why a server-side copy instead of a canvas upload: PIL gives us the same named
resamplers as ComfyUI's ImageScale (lanczos/bicubic/bilinear/area/nearest), keeps
EXIF orientation consistent with h3_studio.load_input_image, and writes a real
PNG/JPEG instead of a re-encoded screenshot. Registered at import when a
PromptServer exists; silently absent headless.
"""

import asyncio
import os
import re

ANNOTATION = re.compile(r"^(.*?)\s*\[(input|output|temp)\]\s*$", re.IGNORECASE)
RESIZE_NAME = re.compile(r"^(.*)_\d+x\d+$")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
MAX_EDGE = 16384


def _resample(method):
    """ComfyUI's ImageScale method names -> PIL resamplers."""
    from PIL import Image
    r = getattr(Image, "Resampling", Image)
    return {
        "nearest": r.NEAREST,
        "nearest-exact": r.NEAREST,
        "bilinear": r.BILINEAR,
        "area": r.BOX,
        "bicubic": r.BICUBIC,
        "lanczos": r.LANCZOS,
    }.get(str(method or "lanczos").strip().lower(), r.LANCZOS)


def _resize_pixels(im, width, height, method="lanczos"):
    """EXIF-correct, alpha-safe resize. Kept free of folder_paths so it can be
    exercised (and reasoned about) without a running ComfyUI."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(im)
    if im.mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")
    elif im.mode not in ("RGB", "RGBA", "L", "LA"):
        im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
    return im.resize((max(1, int(width)), max(1, int(height))),
                     _resample(method))


def _save(im, path):
    ext = os.path.splitext(path)[1].lower()
    kw = {}
    if ext in (".jpg", ".jpeg"):
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        kw = {"quality": 95, "subsampling": 0}
    elif ext == ".webp":
        kw = {"quality": 95, "method": 6}
    elif ext == ".png":
        kw = {"compress_level": 6}
    elif ext == ".gif":
        im = im.convert("RGB")   # PIL cannot write RGBA directly as GIF
    im.save(path, **kw)


def _split_annotation(name):
    m = ANNOTATION.match(name or "")
    if not m:
        return (name or "").strip(), ""
    return m.group(1).strip(), m.group(2).lower()


def _resolve(name):
    """Annotated widget name -> (absolute source path, root dir, rel, annotation).

    Same containment rule as the preview route: a crafted name must not read or
    write outside input/output/temp through the resize endpoint."""
    import folder_paths

    rel, ann = _split_annotation(name)
    norm = rel.replace("\\", "/")
    parts = norm.split("/")
    if (not norm or os.path.isabs(rel) or rel[:1] in ("/", "\\")
            or any(p in ("", ".", "..") for p in parts)):
        raise ValueError("bad path: %s" % rel)
    root = os.path.abspath(folder_paths.get_directory_by_type(ann) if ann
                           else folder_paths.get_input_directory())
    src = os.path.abspath(os.path.join(root, norm))
    if os.path.commonpath([root, src]) != root:
        raise ValueError("bad path: %s" % rel)
    return src, root, norm, ann


def resize_image_file(name, scale=None, width=None, height=None, method="lanczos"):
    """Resize `name` (input/output/temp annotated) into a sibling copy.

    `width`/`height` win when both are positive; otherwise `scale` multiplies the
    SOURCE's pixel dimensions. Returns the annotated name of the result.
    """
    from PIL import Image, ImageOps

    name = (name or "").strip()
    if not name:
        raise ValueError("no image name")
    src, root, rel, ann = _resolve(name)
    if not os.path.isfile(src):
        raise ValueError("source image not found: %s" % rel)
    if os.path.splitext(src)[1].lower() not in IMAGE_EXT:
        raise ValueError("not a still image: %s" % rel)

    # A "<stem>_<w>x<h><ext>" sibling is our own earlier output. Resize from the
    # original base when it still exists, so factors never compound.
    base = src
    stem, ext = os.path.splitext(src)
    m = RESIZE_NAME.match(stem)
    if m:
        cand = m.group(1) + ext
        if os.path.isfile(cand):
            base = cand

    with Image.open(base) as opened:
        opened.load()
        # Orient BEFORE measuring: the editor's preview endpoint (and
        # load_input_image) transpose EXIF, so the pixel dimensions the user
        # sees are the transposed ones. Measuring the raw file would rotate a
        # phone JPEG's target box and squish it.
        im = ImageOps.exif_transpose(opened)
        sw, sh = im.size
        try:
            f = float(scale) if scale is not None else 1.0
        except (TypeError, ValueError):
            f = 1.0
        if width is not None and height is not None and int(width) > 0 and int(height) > 0:
            tw, th = int(width), int(height)
        else:
            f = min(5.0, max(0.1, f))
            tw, th = int(round(sw * f)), int(round(sh * f))
        tw = min(MAX_EDGE, max(1, tw))
        th = min(MAX_EDGE, max(1, th))
        out_dir = os.path.dirname(base)

        # Always suffix with the TARGET pixels. `base` is already the original
        # when a derived sibling existed, so cat_512x512.png at 0.75x becomes
        # cat_768x768.png. A real file that merely LOOKS derived keeps its name
        # (and cannot overwrite an unrelated original): base == src there.
        bstem, bext = os.path.splitext(os.path.basename(base))
        out_name = "%s_%dx%d%s" % (bstem, tw, th, bext)
        out = os.path.join(out_dir, out_name)

        resized = _resize_pixels(im, tw, th, method)
        _save(resized, out)

    # Translate the absolute path back to the folder-relative, annotated name the
    # node's *_file widgets expect.
    rel_out = os.path.relpath(out, root).replace("\\", "/")
    out_annotated = rel_out + (" [%s]" % ann if ann else "")
    rel_base = os.path.relpath(base, root).replace("\\", "/")
    base_annotated = rel_base + (" [%s]" % ann if ann else "")
    return {
        "name": out_annotated,
        "base": base_annotated,
        "width": tw,
        "height": th,
        "source_width": sw,
        "source_height": sh,
    }


def image_file_size(name):
    """True, EXIF-transposed pixel size of a widget-named image.

    The preview endpoint caps display copies at 2048px, so the browser cannot
    report the dimensions of a 4K/8K still. 'Set as video size' must use the
    real file size, not the preview's."""
    from PIL import Image, ImageOps

    src, _root, rel, _ann = _resolve((name or "").strip())
    if not os.path.isfile(src):
        raise ValueError("source image not found: %s" % rel)
    with Image.open(src) as im:
        w, h = ImageOps.exif_transpose(im).size
    return {"width": int(w), "height": int(h)}


def video_file_info(name):
    """Lightweight container metadata for a video widget name (no frame decode).

    Used by the editor's VIDEO REF inspector to show source dimensions/fps and
    explain how a 30/60+ fps file is resampled to H3's 24 fps (length kept).
    """
    src, _root, rel, _ann = _resolve((name or "").strip())
    if not os.path.isfile(src):
        raise ValueError("source video not found: %s" % rel)
    try:
        import av
    except Exception as exc:
        raise ValueError("PyAV is unavailable: %s" % exc)
    with av.open(src) as container:
        if not container.streams.video:
            raise ValueError("no video stream in %s" % rel)
        st = container.streams.video[0]
        fps = 0.0
        for rate in (st.average_rate, st.guessed_rate, st.base_rate):
            try:
                if rate:
                    fps = float(rate)
                    break
            except Exception:
                pass
        duration = 0.0
        if container.duration:
            duration = float(container.duration) / float(av.time_base)
        elif st.duration is not None and st.time_base is not None:
            duration = float(st.duration * st.time_base)
        frames = int(st.frames or 0)
        vw, vh = int(st.codec_context.width), int(st.codec_context.height)
        has_audio = bool(container.streams.audio)
    return {
        "name": rel,
        "width": vw,
        "height": vh,
        "fps": round(fps, 4),
        "duration": round(duration, 4),
        "frames": frames,
        "has_audio": has_audio,
    }


def register():
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return  # headless import: nothing to attach to
    try:
        routes = PromptServer.instance.routes
    except Exception:
        return

    @routes.get("/h3ted/video_info")
    async def h3ted_video_info(request):
        name = request.rel_url.query.get("name", "")
        if not name.strip():
            return web.json_response({"error": "name is required"}, status=400)
        try:
            result = await asyncio.to_thread(video_file_info, name.strip())
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": "%s: %s" % (type(exc).__name__, exc)},
                                     status=500)
        return web.json_response(result)

    @routes.get("/h3ted/image_size")
    async def h3ted_image_size(request):
        name = request.rel_url.query.get("name", "")
        if not name.strip():
            return web.json_response({"error": "name is required"}, status=400)
        try:
            result = await asyncio.to_thread(image_file_size, name)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": "%s: %s" % (type(exc).__name__, exc)},
                                     status=500)
        return web.json_response(result)

    @routes.post("/h3ted/resize_image")
    async def h3ted_resize_image(request):
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad json"}, status=400)
        name = body.get("name")
        if not isinstance(name, str) or not name.strip():
            return web.json_response({"error": "name is required"}, status=400)
        method = body.get("method", "lanczos")
        try:
            result = await asyncio.to_thread(
                resize_image_file, name.strip(), body.get("scale"),
                body.get("width"), body.get("height"), method)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": "%s: %s" % (type(exc).__name__, exc)},
                                     status=500)
        return web.json_response(result)
