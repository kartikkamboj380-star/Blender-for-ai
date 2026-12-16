# SPDX-License-Identifier: GPL-2.0-or-later
"""Render backends: real Blender (Cycles/EEVEE) and the built-in software previewer."""
from __future__ import annotations

from ..errors import BackendUnavailableError
from .base import Backend, FrameRequest, FrameResult, Timer


def get_backend(name: str, opts: dict | None = None) -> Backend:
    name = (name or "cycles").lower()
    if name in ("preview", "software", "builtin"):
        from .preview import PreviewBackend

        return PreviewBackend(opts)
    if name in ("cycles", "eevee", "eevee_next", "workbench", "blender"):
        from .blender import BlenderBackend

        return BlenderBackend(opts, engine=None if name == "blender" else name)
    raise BackendUnavailableError(f"unknown render backend {name!r}",
                                 detail=["cycles", "eevee", "workbench", "preview"])


__all__ = ["get_backend", "Backend", "FrameRequest", "FrameResult", "Timer"]
