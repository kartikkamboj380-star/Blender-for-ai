# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik. Licensed under GPL-2.0-or-later, the same
# license as Blender, so this work may be linked with and derived from Blender.
"""KARTIK AI STUDIO -- an AI-first 3D creation and video production engine built on Blender.

The package is import-safe without Blender installed: heavy backends are imported lazily
so that the scene document, procedural geometry, animation and command API all work in a
plain Python process (useful for authoring, CI, and agent-side planning).
"""

from __future__ import annotations

__version__ = "1.0.0"
VERSION = (1, 0, 0)
PRODUCT = "KARTIK AI STUDIO"
SCENE_FORMAT_VERSION = 3

__all__ = [
    "__version__",
    "VERSION",
    "PRODUCT",
    "SCENE_FORMAT_VERSION",
    "SceneSpec",
    "new_scene",
    "load_scene",
    "Studio",
    "capabilities",
]


def __getattr__(name: str):  # lazy re-exports keep import cost near zero
    if name in ("SceneSpec", "new_scene", "load_scene"):
        from . import scene as _scene

        return {
            "SceneSpec": _scene.SceneSpec,
            "new_scene": _scene.new_scene,
            "load_scene": _scene.load_scene,
        }[name]
    if name == "Studio":
        from .studio import Studio

        return Studio
    if name == "capabilities":
        from .ai.commands import capabilities

        return capabilities
    raise AttributeError(f"module 'kartik' has no attribute {name!r}")
