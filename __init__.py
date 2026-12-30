import logging

from .h3_studio import comfy_entrypoint

# The turbo LoRA rebuilds the DiT's adaln row table itself and omits audio
# conditioning, so any reference audio crashes it. Patch before any workflow runs --
# the buggy call site is a closure built when the LoRA is applied, so this has to be
# in place first. If the turbo pack has not loaded yet (custom_nodes import in
# alphabetical order, and "H3TED" sorts before "MiniMax-H3-Turbo"), this
# arranges to patch at the start of the next prompt instead, which is still before
# any node executes. No-op when that pack is not installed, and idempotent if the
# original H3 Studio pack already installed the same shim.
try:
    from . import turbo_compat

    turbo_compat.install(at_import=True)
except Exception as exc:  # never let a compat shim break the pack's own load
    logging.warning("H3-TED: turbo compatibility shim skipped (%s: %s)",
                    type(exc).__name__, exc)

# orientation-correct thumbnail endpoint (no-op headless)
try:
    from . import h3_preview  # noqa: F401  (registers its route at import)
except Exception as exc:
    logging.warning("H3-TED: preview endpoint skipped (%s: %s)",
                    type(exc).__name__, exc)

# reel export endpoint (no-op headless)
try:
    from . import h3_reel  # noqa: F401  (registers its route at import)
except Exception as exc:
    logging.warning("H3-TED: reel export skipped (%s: %s)",
                    type(exc).__name__, exc)

# frozen-tail scan for the reel (no-op headless)
try:
    from . import h3_freeze

    h3_freeze.register()
except Exception as exc:
    logging.warning("H3-TED: freeze scan endpoint skipped (%s: %s)",
                    type(exc).__name__, exc)

# keyframe/reference resize-and-save endpoint (no-op headless)
try:
    from . import h3_assets

    h3_assets.register()
except Exception as exc:
    logging.warning("H3-TED: image resize endpoint skipped (%s: %s)",
                    type(exc).__name__, exc)

# Openverse free image/audio search proxy (no-op headless)
try:
    from . import h3_web_media  # noqa: F401  (registers its routes at import)
except Exception as exc:
    logging.warning("H3-TED: web media search skipped (%s: %s)",
                    type(exc).__name__, exc)

# Optional Motion Transfer capability status (TARA / LoRA discovery; read-only)
try:
    from . import h3_motion_ext

    h3_motion_ext.register()
except Exception as exc:
    logging.warning("H3-TED: motion extension status skipped (%s: %s)",
                    type(exc).__name__, exc)

WEB_DIRECTORY = "./web"

__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
