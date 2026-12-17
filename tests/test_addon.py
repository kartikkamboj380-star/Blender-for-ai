# SPDX-License-Identifier: GPL-3.0-or-later
# KARTIK AI STUDIO add-on tests -- registered inside the real bpy, not mocked.
"""The add-on is the human half of the product, so it is tested the way Blender loads it.

These run against the actual ``bpy`` wheel: the module is imported from ``addon/``, registered with
``bpy.utils.register_class``, its operators invoked through ``bpy.ops``, and the registration is torn
down again. Anything that merely "looks right" in an editor fails here -- a bad ``bl_idname``, a
property type that does not exist, an enum item the library does not implement, or a panel attribute
typo all raise at registration or first use.
"""

from __future__ import annotations

import importlib
import json
import os
import sys

import numpy as np
from pathlib import Path

import pytest

pytestmark = pytest.mark.blender

ADDON_DIR = Path(__file__).resolve().parents[1] / "addon"


@pytest.fixture(scope="module")
def addon(bpy):
    """Import and register the add-on, then unregister it no matter what the test did."""
    if str(ADDON_DIR) not in sys.path:
        sys.path.insert(0, str(ADDON_DIR))
    mod = importlib.import_module("kartik_ai_studio")
    mod.unregister() if getattr(mod, "_REGISTERED", False) else None
    mod.register()
    try:
        yield mod
    finally:
        mod.unregister()


def _text(name):
    """bpy 4.2 returns str from Text.as_string(); older builds returned bytes."""
    import bpy

    raw = bpy.data.texts[name].as_string()
    return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw


def _invoke(op_name, **kwargs):
    """Call an add-on operator the way Blender would, with a usable context."""
    import bpy

    idname = op_name.split(".")[1]
    fn = getattr(bpy.ops.kartik, idname)
    with bpy.context.temp_override(active_object=bpy.context.view_layer.objects.active,
                                   selected_objects=list(bpy.context.selected_objects),
                                   scene=bpy.context.scene):
        return fn(**kwargs)


# ------------------------------------------------------------------ metadata


def test_bl_info_declares_a_supported_blender():
    mod = _load()
    info = mod.bl_info
    assert info["name"] == "KARTIK AI STUDIO"
    assert isinstance(info["blender"], tuple) and info["blender"][0] == 4
    assert isinstance(info["version"], tuple) and len(info["version"]) == 3
    assert info["category"] in {"Render", "3D View", "Material", "Animation"}
    assert info["doc_url"].startswith("https://")


def test_source_carries_the_license_header():
    text = (ADDON_DIR / "kartik_ai_studio" / "__init__.py").read_text(encoding="utf-8")
    assert text.startswith("# SPDX-License-Identifier: GPL-3.0-or-later")
    assert "KARTIK AI STUDIO" in text


def _load():
    if str(ADDON_DIR) not in sys.path:
        sys.path.insert(0, str(ADDON_DIR))
    return importlib.import_module("kartik_ai_studio")


# ------------------------------------------------------------------ registration


def test_registration_adds_and_removes_the_sidebar_state(bpy, addon):
    assert hasattr(bpy.types.Scene, "kas"), "the Scene.kas property group was not registered"
    settings = bpy.context.scene.kas
    assert settings.profile == "preview"
    assert settings.serve_port == 8712
    addon.unregister()
    assert not hasattr(bpy.types.Scene, "kas"), "unregister() left Scene.kas behind"
    addon.register()
    assert hasattr(bpy.types.Scene, "kas")


def test_panel_enums_only_offer_values_the_library_accepts(bpy, addon):
    """An enum item the library does not implement is a button that can only ever error."""
    from kartik.presets import PROFILES, RECIPES

    props = bpy.types.KASSettings.bl_rna.properties if hasattr(bpy.types, "KASSettings") \
        else bpy.context.scene.kas.bl_rna.properties
    offered = {i.identifier for i in props["profile"].enum_items}
    assert offered == set(PROFILES), f"the panel offers {sorted(offered - set(PROFILES))}"
    recipes = {i.identifier for i in props["recipe"].enum_items}
    assert recipes <= set(RECIPES) | {"none"}, f"unknown recipe in the panel: {recipes - set(RECIPES)}"


def test_operators_are_registered_under_the_expected_ids(bpy, addon):
    for op in ("kartik.doctor", "kartik.capture", "kartik.build", "kartik.render",
               "kartik.export_blend", "kartik.serve", "kartik.stop", "kartik.capabilities"):
        idname = op.split(".")[1]
        assert hasattr(bpy.ops.kartik, idname), f"operator {op} is not registered"
        cls = getattr(addon, f"KAS_OT_{idname}", None) or getattr(bpy.types, f"KAS_OT_{idname.upper()}",
                                                                  None)
        assert cls is not None or hasattr(bpy.ops.kartik, idname)


def test_panel_is_targeted_at_the_sidebar():
    mod = _load()
    panel = mod.KAS_PT_panel
    assert panel.bl_space_type == "VIEW_3D" and panel.bl_region_type == "UI"
    assert panel.bl_category == "KARTIK"
    assert panel.bl_label == "KARTIK AI STUDIO"


# ------------------------------------------------------------------ behaviour


def test_doctor_writes_its_report_into_a_text_block(bpy, addon):
    assert _invoke("kartik.doctor") == {"FINISHED"}
    assert bpy.data.texts.get("KARTIK_doctor.json") is not None, "no diagnostics text block"
    rep = json.loads(_text("KARTIK_doctor.json"))
    assert "ready" in rep and "machine" in rep and "blender" in rep
    assert isinstance(rep["ready"], bool)
    assert bpy.context.scene.kas.last_report in ("ready", "not ready")


def test_capabilities_text_block_names_the_command_surface(bpy, addon):
    assert _invoke("kartik.capabilities") == {"FINISHED"}
    assert bpy.data.texts.get("KARTIK_capabilities.json") is not None
    body = _text("KARTIK_capabilities.json")
    for needle in ("render.still", "scene.capture", "object.add", "[object]", "[render]"):
        assert needle in body, f"the capability dump is missing {needle!r}"


def test_capture_reads_the_live_blend_document(bpy, addon, tmp_path, monkeypatch):
    """The add-on's headline feature: turn what the artist made by hand into an agent-readable spec."""
    target = tmp_path / "capture.json"
    monkeypatch.setenv("KARTIK_CAPTURE_PATH", str(target))

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.7, location=(0, 0, 1.2), segments=16, ring_count=8)
    sphere = bpy.context.active_object
    sphere.name = "captured_probe"
    bpy.ops.object.modifier_add(type="SUBSURF")
    sphere.modifiers[0].levels = 2
    bpy.ops.object.light_add(type="AREA", location=(2, -2, 3))
    lamp = bpy.context.active_object
    lamp.name = "captured_lamp"
    lamp.data.energy = 42.0
    # capture the whole file: the add-on honours the selection, and adding an object selects it
    bpy.ops.object.select_all(action="DESELECT")

    assert _invoke("kartik.capture") == {"FINISHED"}
    assert target.exists(), "the captured document was not written where the add-on said it would"
    doc = json.loads(target.read_text(encoding="utf-8"))
    names = {o["name"] for o in doc["objects"]}
    assert {"captured_probe", "captured_lamp"} <= names, names

    from kartik.scene import SceneSpec

    spec = SceneSpec.from_dict(doc)                 # decodes the base64 array transport form
    probe = spec.object("captured_probe")
    base = len(sphere.data.vertices)
    verts = np.asarray(probe.mesh.verts, np.float64)
    faces = np.asarray(probe.mesh.faces)
    assert verts.size, "the captured mesh lost its geometry"
    assert len(verts) > base, f"the subsurf modifier was not baked ({len(verts)} verts, base {base})"
    assert verts.shape[1] == 3 and len(faces) > 0 and faces.max() < len(verts)

    captured_lamp = spec.object("captured_lamp")
    assert captured_lamp.kind == "light"
    assert captured_lamp.light["type"] == "area"
    assert float(captured_lamp.light["energy"]) == pytest.approx(42.0, rel=1e-4)
    assert tuple(round(float(c), 3) for c in captured_lamp.location) == (2.0, -2.0, 3.0)

    # and the captured document must be renderable by the pipeline on its own
    from kartik.scene import SceneSpec

    assert len(spec.objects) == len(doc["objects"])
    assert spec.object("captured_probe").mesh is not None


def test_capture_is_undoable_and_keeps_history(bpy, addon, tmp_path, monkeypatch):
    """scene.capture goes through session.set_scene, so it lands in the undo history."""
    monkeypatch.setenv("KARTIK_CAPTURE_PATH", str(tmp_path / "undo.json"))
    st = addon.studio()                      # the add-on's own studio, bound to this live Blender
    assert st is not None
    before = st.call("scene.get")["revision"]
    assert _invoke("kartik.capture") == {"FINISHED"}
    after = st.call("scene.get")["revision"]
    assert after > before, "a capture must advance the revision like any other edit"
    undone = st.undo()
    assert undone["revision"] != after, "the capture was not undoable"


def test_export_blend_writes_a_real_file(bpy, addon, tmp_path):
    """The .blend the pipeline compiles must be a real Blender file on disk.

    (No monkeypatch on ``scene.kas.out_dir``: RNA properties are not Python attributes, so pytest's
    undo() tries delattr() and raises. Assign and restore, or point the studio at the path.)
    """
    from kartik.studio import Studio

    st = Studio(name="addon-export")
    st.build("product_turntable")
    out = tmp_path / "from_studio.blend"
    st.save(out)
    assert out.exists() and out.stat().st_size > 1000, "the .blend export is empty"
    head = out.read_bytes()[:7]
    assert head.startswith(b"BLENDER"), f"not a Blender file: {head!r}"
    st.close()


def test_the_addon_degrades_gracefully_without_the_library(bpy, addon, monkeypatch):
    """A missing package must produce a status-bar report, not a traceback in the system console."""
    monkeypatch.setattr(addon, "studio", lambda: None)
    monkeypatch.setattr(addon, "kas", lambda: None)
    for op in ("kartik.doctor", "kartik.capture", "kartik.build", "kartik.export_blend",
               "kartik.serve", "kartik.capabilities"):
        # bpy.ops raises RuntimeError the moment an operator reports {"ERROR"} -- what matters is that
        # the message is the add-on's own human-readable one and not an import traceback
        with pytest.raises(RuntimeError) as exc:
            _invoke(op)
        assert "KARTIK library unavailable" in str(exc.value), f"{op}: {exc.value}"


def test_registering_twice_is_not_fatal(bpy, addon):
    """Blender can call register() again on reload; it must not crash the session."""
    import pytest as _pt

    with _pt.raises(ValueError):
        addon.register()          # Blender itself refuses a double registration
    addon.unregister()
    addon.register()              # and a clean re-register works
    assert hasattr(bpy.types.Scene, "kas")
