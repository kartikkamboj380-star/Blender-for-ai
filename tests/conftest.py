# SPDX-License-Identifier: GPL-2.0-or-later
"""Shared fixtures and markers for the KARTIK AI STUDIO test suite.

Markers
-------
``blender``   needs the real ``bpy`` import (Cycles/EEVEE/libav). Skipped automatically when Blender
              cannot be loaded, which is the normal state on a machine with no GL drivers *and* no
              stub libraries -- the rest of the suite must still prove the product.
``slow``      takes more than a couple of seconds (full renders, encodes).

Nothing here monkeypatches Blender. ``kartik.bootstrap`` is the only thing that touches the import, so
tests go through it and get the same stub-preload behaviour as production.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kartik.bootstrap import have_blender, load_bpy  # noqa: E402
from kartik.scene import new_scene  # noqa: E402

HAVE_BLENDER = have_blender()


def pytest_configure(config):
    config.addinivalue_line("markers", "blender: requires the bpy (Blender) backend")
    config.addinivalue_line("markers", "slow: real render/encode, several seconds")


def pytest_collection_modifyitems(config, items):
    if HAVE_BLENDER:
        return
    skip = pytest.mark.skip(reason="bpy not importable (run ./install.sh)")
    for item in items:
        if "blender" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def bpy():
    return load_bpy()


@pytest.fixture(scope="session")
def blender_available() -> bool:
    return HAVE_BLENDER


@pytest.fixture
def tmp_out(tmp_path) -> Path:
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KAS_HEADLESS", "1")
    return out


@pytest.fixture
def scene():
    """A small hand-built scene: the default subject for document/render/command tests."""
    from helpers import add

    spec = new_scene("pytest_scene")
    add(spec, name="ground", primitive="plane", params={"size": 12.0, "divisions": 4},
        material="plaster")
    add(spec, name="hero", primitive="uv_sphere", params={"radius": 0.6, "segments": 16},
        location=[0.0, 0.0, 0.65], material="gold")
    add(spec, name="key", kind="light", location=[3.0, -2.0, 4.0],
        light={"type": "sun", "energy": 3.0, "color": "#fff3e0"})
    add(spec, name="cam", kind="camera", location=[4.0, -4.0, 2.2],
        camera={"lens": 40.0, "sensor_width": 36.0})
    spec.camera = "cam"
    spec.frame_start, spec.frame_end, spec.fps = 1, 24, 24
    return spec


@pytest.fixture
def session(scene):
    from kartik.ai.session import Session

    return Session(scene=scene, name="pytest")


@pytest.fixture
def studio(session):
    from kartik.studio import Studio

    kas = Studio()
    kas.session = session
    yield kas
    kas.close()


@pytest.fixture
def rng():
    return np.random.default_rng(20260)


@pytest.fixture(scope="session")
def render_dir():
    """Scratch directory for renders that must survive between tests."""
    d = ROOT / "out" / "tests"
    d.mkdir(parents=True, exist_ok=True)
    return d
