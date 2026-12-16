# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Backend base types shared by the Blender and preview renderers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from ..errors import KartikError

ProgressFn = Callable[[dict], None]


@dataclass
class FrameResult:
    """One rendered frame, wherever it came from."""

    frame: int
    path: str | None = None
    width: int = 0
    height: int = 0
    seconds: float = 0.0
    backend: str = ""
    engine: str = ""                       # engine that ACTUALLY rendered ("cycles", "preview", ...)
    samples: int = 0
    image: np.ndarray | None = None       # linear float32 (H,W,3) when keep_image=True
    passes: dict = field(default_factory=dict)
    peak_rss_mb: float = 0.0
    engine_mem_mb: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()
                if k not in ("image", "passes") or v in (None, {})} | {
            "has_image": self.image is not None,
            "passes": sorted(self.passes),
        }


@dataclass
class FrameRequest:
    """Everything needed to render one frame, already budget-adjusted."""

    scene: Any
    frame: int = 1
    width: int = 1920
    height: int = 1080
    samples: int = 128
    out_path: str | None = None
    camera: str | None = None
    passes: tuple[str, ...] = ()
    keep_image: bool = False
    denoise: bool = True
    seed: int = 0
    progress: ProgressFn | None = None


class Backend:
    """Interface every KARTIK render backend implements."""

    name = "base"
    photoreal = False
    needs_engine = False
    supports_passes: tuple[str, ...] = ()
    supports_animation = True

    def __init__(self, opts: dict | None = None):
        self.opts = dict(opts or {})
        self.last_error: str = ""

    # -- capability negotiation --------------------------------------------
    def available(self) -> tuple[bool, str]:
        return True, ""

    def capabilities(self) -> dict:
        return {
            "name": self.name,
            "photoreal": self.photoreal,
            "needs_engine": self.needs_engine,
            "passes": list(self.supports_passes),
            "animation": self.supports_animation,
            "max_resolution": self.opts.get("max_resolution", [8192, 8192]),
        }

    # -- rendering ----------------------------------------------------------
    def render_still(self, req: FrameRequest) -> FrameResult:
        raise NotImplementedError

    def render_frames(self, reqs: Iterable[FrameRequest]) -> Iterable[FrameResult]:
        for r in reqs:
            yield self.render_still(r)

    def build(self, scene) -> dict:
        """Materialise the scene into the backend (Blender data-blocks, BVH, ...)."""
        raise NotImplementedError

    def cleanup(self) -> None:
        return None

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _emit(req: FrameRequest, **kw) -> None:
        if req.progress:
            req.progress({"type": "frame", "frame": req.frame, "backend": getattr(req, "backend", ""),
                          **kw})


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t0
        return False
