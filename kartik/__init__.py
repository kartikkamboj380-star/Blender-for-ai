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
    if name == "studio":
        # ``kartik.studio`` resolves to the submodule, so the factory documented as
        # ``kartik.studio(...)`` was unreachable -- an agent following the docstring got
        # "module is not callable". Bind a callable that also carries the module's names.
        import importlib

        _studio_mod = importlib.import_module(".studio", __name__)

        def _factory(**kwargs):
            return _studio_mod.Studio(**kwargs)

        _factory.__doc__ = "Create a :class:`kartik.studio.Studio` (see ``kartik.studio``)."
        _factory.Studio = _studio_mod.Studio
        _factory.studio = _studio_mod.studio
        _factory.module = _studio_mod
        globals()["studio"] = _factory
        return _factory
    if name == "capabilities":
        from .ai.commands import capabilities

        return capabilities
    raise AttributeError(f"module 'kartik' has no attribute {name!r}")
