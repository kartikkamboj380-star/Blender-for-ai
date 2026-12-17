# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Headless Blender enablement.

Two jobs:

1. :func:`load_bpy` imports the official ``bpy`` module (Blender as a Python module) in a
   machine that has no display server.  The ``bpy`` wheel is still linked against X11/OpenGL
   and the optional CUDA/HIP/oneAPI backends; in a container those libraries are missing, so we
   pre-load the generated stub objects (:file:`vendor/stublibs`) with ``RTLD_GLOBAL`` and the
   dynamic loader resolves them without ever calling into them.  Because we load the stubs
   *after* trying a real import, a workstation with real drivers is never affected and keeps
   GPU rendering.

2. :func:`configure` puts Blender into the state KARTIK expects: background/empty scene,
   Cycles add-on enabled, device chosen from what actually works, and memory-saver defaults.

Everything here is safe to call repeatedly (idempotent) and must run on the main thread.
"""

from __future__ import annotations

import contextlib
import ctypes
import glob
import os
import sys
import threading
from pathlib import Path
from typing import Any

from .errors import BackendUnavailableError
from .memory import detect_machine

__all__ = ["load_bpy", "have_blender", "configure", "devices", "stub_status", "shutdown",
           "blender_version", "headless_env"]

_bpy: Any = None
_tried = False
_lock = threading.Lock()
_stubs_loaded: list[str] = []
_state: dict[str, Any] = {}

_ROOT = Path(__file__).resolve().parent.parent
_STUB_DIRS = [
    _ROOT / "vendor" / "stublibs",
    Path(os.environ.get("KARTIK_STUB_DIR", "")),
    _ROOT / "lib" / "stublibs",
]


def headless_env() -> dict:
    """Environment KARTIK exports to any child Blender process."""
    d: dict[str, str] = {"KARTIK_HEADLESS": "1", "DISPLAY": ""}
    stub = next((p for p in _STUB_DIRS if p.is_dir() and list(p.glob("lib*.so*"))), None)
    if stub:
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        d["LD_LIBRARY_PATH"] = f"{stub}{os.pathsep + cur if cur else ''}"
    return {k: v for k, v in d.items() if v or k == "DISPLAY"}


def _preload_stubs() -> list[str]:
    """RTLD_GLOBAL-load every stub library we generated. Returns the ones that loaded."""
    loaded: list[str] = []
    for d in _STUB_DIRS:
        if not d or not d.is_dir():
            continue
        for so in sorted(glob.glob(str(d / "lib*.so*"))):
            try:
                ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                loaded.append(os.path.basename(so))
            except OSError:
                continue
        if loaded:
            break
    return loaded


def load_bpy(force: bool = False) -> Any:
    """Import and return ``bpy``, or raise :class:`BackendUnavailableError`.

    Order of attempts: plain import (real workstation) -> stub-assisted import (container).
    """
    global _bpy, _tried
    with _lock:
        if _bpy is not None and not force:
            return _bpy
        if _tried and not force:
            raise _state["error"]
        _tried = True
        try:
            import bpy  # type: ignore

            _bpy = bpy
            return bpy
        except Exception as first:  # noqa: BLE001 - we retry with stubs below
            err1 = first
        global _stubs_loaded
        _stubs_loaded = _preload_stubs()
        try:
            import bpy  # type: ignore

            _bpy = bpy
            return bpy
        except Exception as second:  # noqa: BLE001
            from .errors import BackendUnavailableError as BUE

            msg = (
                "the 'bpy' module (Blender as a Python package) could not be imported.\n"
                f"  direct import : {type(err1).__name__}: {err1}\n"
                f"  with stubs    : {type(second).__name__}: {second}\n"
                "  fix: ./install.sh            (installs bpy + builds stub libs)\n"
                "       python scripts/bootstrap/make_stub_libs.py --probe"
            )
            exc = BUE(msg)
            _state["error"] = exc
            raise exc from second


@contextlib.contextmanager
def quiet(enabled: bool = True):
    """Silence C-level stdout/stderr (Blender's per-sample progress lines) inside the block.

    ``bpy.ops.render.render()`` writes progress from C++, so it bypasses ``contextlib.redirect_stdout``
    and floods the JSON line protocol / agent transcript with hundreds of ``Fra:1 Mem:...`` lines.
    Redirecting the file descriptors is the only thing that works, and it is restored afterwards.
    """
    if not enabled:
        yield
        return
    try:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError, AttributeError):
                pass
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        yield
        return
    saved = {}
    try:
        # Redirect the *process* descriptors, not ``sys.stdout``: a wrapper without a real file
        # descriptor (pytest's capture object, an io.StringIO in an embedded host, a closed stream)
        # raised UnsupportedOperation out of this generator and took the whole render probe down with
        # it -- "doctor" then reported ``ok: false`` on a machine that renders fine. Blender's C++
        # writes to fd 1 whatever Python's sys.stdout happens to be, so fd 1 is what must be muted.
        for fd in (1, 2):
            try:
                saved[fd] = os.dup(fd)
                os.dup2(devnull, fd)
            except OSError:
                continue
        yield
    finally:
        for fd, backup in saved.items():
            try:
                os.dup2(backup, fd)
            except OSError:
                pass
            os.close(backup)
        os.close(devnull)


def have_blender() -> bool:
    try:
        load_bpy()
        return True
    except BackendUnavailableError:
        return False


def blender_version() -> str:
    try:
        return load_bpy().app.version_string  # type: ignore[attr-defined]
    except Exception:
        return ""


def stub_status() -> dict:
    return {
        "stub_dir": next((str(p) for p in _STUB_DIRS if p.is_dir() and list(p.glob("lib*.so*"))), None),
        "loaded": list(_stubs_loaded),
        "note": "stubs only stand in for X11/OpenGL/GPU drivers; Cycles CPU rendering is unaffected",
    }


def devices(verbose: bool = False) -> dict:
    """Which Cycles devices genuinely work here (never guess - probe the prefs)."""
    machine = detect_machine()
    out = {"cpu": True, "gpu": [], "cuda": False, "optix": False, "hip": False,
           "metal": False, "oneapi": False, "vram_mb": machine.gpu_memory_total_mb,
           "eevee": False, "reason": ""}
    try:
        bpy = load_bpy()
    except BackendUnavailableError as e:
        out["reason"] = str(e).splitlines()[0]
        return out
    try:
        prefs = bpy.context.preferences.addons.get("cycles")
        if prefs is None:
            try:
                bpy.ops.preferences.addon_enable(module="cycles")
                prefs = bpy.context.preferences.addons.get("cycles")
            except Exception as e:  # noqa: BLE001
                out["reason"] = f"cycles add-on unavailable: {e}"
                return out
        if prefs is None:
            out["reason"] = "cycles preferences not found"
            return out
        cp = prefs.preferences
        for compute_type, key in (("OPTIX", "optix"), ("CUDA", "cuda"), ("HIP", "hip"),
                                  ("METAL", "metal"), ("ONEAPI", "oneapi")):
            try:
                cp.compute_device_type = compute_type
                cp.get_devices()
                found = [d.name for d in cp.devices if d.type == compute_type and d.type != "CPU"]
                if found:
                    out[key] = True
                    out["gpu"].extend(found)
            except Exception:
                continue
        try:
            cp.compute_device_type = "NONE"
            cp.get_devices()
            out["cpu"] = any(d.type == "CPU" for d in cp.devices)
        except Exception:
            pass
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"device probe failed: {e}"
    # EEVEE (BLENDER_EEVEE_NEXT) needs a real GL context; with stub libraries it will crash,
    # so we only advertise it when an actual GPU driver is present.
    out["eevee"] = bool(out["gpu"]) and not _stubs_loaded
    out["gpu"] = sorted(set(out["gpu"]))
    if verbose:
        print("[bpy] devices:", out)
    return out


def configure(reload_scene: bool = True, threads: int | None = None) -> dict:
    """Put Blender in the deterministic headless state KARTIK renders from."""
    bpy = load_bpy()
    machine = detect_machine()
    if reload_scene:
        try:
            bpy.ops.wm.read_factory_settings(use_empty=True)
        except Exception:  # pragma: no cover - older/factory-less builds
            for ob in list(bpy.data.objects):
                bpy.data.objects.remove(ob, do_unlink=True)
    # Never let Blender try to talk to a display or write temp files into ~.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "" if not devices()["cuda"] else os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    try:
        bpy.ops.preferences.addon_enable(module="cycles")  # type: ignore[attr]
    except Exception:
        pass
    scene = bpy.context.scene
    scene.render.threads_mode = "FIXED" if threads else "AUTO"
    if threads:
        scene.render.threads = int(max(1, min(threads, machine.cores)))
    # Keep crash backups out of the workspace and out of the git tree.
    try:
        bpy.context.preferences.filepaths.use_autopack = False
        bpy.context.preferences.filepaths.save_version = 0
    except Exception:
        pass
    _state["configured"] = True
    return {
        "blender": bpy.app.version_string,
        "build": bpy.app.build_factory,
        "modes": list(bpy.app.translations.modules) if False else ["background"],
        "cores": machine.cores,
        "stub_libraries": len(_stubs_loaded),
    }


def shutdown() -> None:
    """Best-effort release of Blender data-blocks between jobs (memory hygiene).

    The pipeline prefers a full subprocess recycle for hard guarantees; this is the in-process
    fallback used by the interactive session.
    """
    if _bpy is None:
        return
    try:
        for coll in ("meshes", "curves", "materials", "textures", "images", "lights",
                     "cameras", "actions", "node_groups"):
            seq = getattr(_bpy.data, coll, None)
            if seq is None:
                continue
            for block in list(seq):
                if block.users == 0:
                    try:
                        seq.remove(block)
                    except Exception:
                        pass
        try:
            _bpy.ops.object.select_all(action="DESELECT")
        except Exception:
            pass
    except Exception:
        pass
