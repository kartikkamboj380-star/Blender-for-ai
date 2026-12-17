# SPDX-License-Identifier: GPL-3.0-or-later
# KARTIK AI STUDIO add-on -- (c) Kartik -- GPL-3.0-or-later.
"""KARTIK AI STUDIO inside Blender: the human half of an agent-operable pipeline.

The library lets an AI agent drive Blender. This add-on lets the artist who is *already* sitting in
Blender reach the same command bus without leaving the viewport, and it lets an agent reach the
artist's live session:

* **Capture** reads the open .blend back into a SceneSpec (``scene.capture``) -- modifiers baked,
  lights, cameras, animation -- so an agent can reason about work a human made by hand.
* **Serve** opens the HTTP/stdio control API *from inside this running Blender*, so an external
  agent drives the file on screen instead of a copy of it.
* **Render** runs the production pipeline through the same budget planner the CLI uses, as a
  cancellable modal job with real progress, and reports RAM/seconds afterwards.
* **Diagnose** dumps ``system.capabilities``/``system.doctor`` into a text block that can be pasted
  into an agent's context.

Everything goes through :mod:`kartik.ai` -- there is not one duplicated line of rendering logic here.
If the library is missing, the add-on still registers and says so plainly instead of tracebacking.
"""

bl_info = {
    "name": "KARTIK AI STUDIO",
    "author": "Kartik",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > KARTIK",
    "description": "Agent-operable production pipeline: capture this .blend, render with a memory budget, expose the control API",
    "category": "Render",
    "doc_url": "https://github.com/kartikkamboj380-star/Blender-for-ai",
    "support": "COMMUNITY",
}

import json
import os
import sys
import time

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import AddonPreferences, Operator, Panel, PropertyGroup


# --------------------------------------------------------------------------- library access

_KAS = None
_IMPORT_ERROR = ""
_PATHS_READY = False


def _candidate_roots():
    """Where the ``kartik`` package could live, most specific first."""
    here = os.path.dirname(os.path.abspath(__file__))
    out = [
        os.path.abspath(os.path.join(here, "..", "..")),          # the repo itself
        os.path.abspath(os.path.join(here, "..")),
    ]
    env = os.environ.get("KARTIK_REPO")
    if env:
        out.insert(0, os.path.abspath(env))
    prefs = getattr(getattr(bpy, "context", None), "preferences", None)
    if prefs is not None:
        addon = prefs.addons.get(__name__)
        if addon and getattr(addon, "preferences", None):
            custom = getattr(addon.preferences, "repo_path", "")
            if custom:
                out.insert(0, os.path.abspath(os.path.expanduser(custom)))
    return out


def kas():
    """Return the ``kartik`` package, importing it from the repo if Blender did not find it."""
    global _KAS, _IMPORT_ERROR, _PATHS_READY
    if _KAS is not None:
        return _KAS
    import importlib

    # draw() calls this every viewport redraw, so the sys.path walk happens once per enable rather
    # than once per frame; re-enabling the add-on (or changing repo_path) resets it
    if not _PATHS_READY:
        for root in _candidate_roots():
            if os.path.isdir(os.path.join(root, "kartik")) and root not in sys.path:
                sys.path.insert(0, root)
        _PATHS_READY = True
    try:
        _KAS = importlib.import_module("kartik")
    except Exception as exc:  # noqa: BLE001 - the panel must still draw
        _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
        return None
    return _KAS


def studio():
    """One shared Studio facade bound to *this* Blender session (the live scene, not a copy)."""
    lib = kas()
    if lib is None:
        return None
    global _STUDIO
    if _STUDIO is None:
        _STUDIO = lib.studio.Studio(name="blender")
    return _STUDIO


_STUDIO = None


def _try(op, label, fn):
    """Run a library call, turning a structured error into a Blender report.

    ``Studio.call`` returns the unwrapped command result and *raises* KartikError on failure, so an
    unguarded call in an operator sends a traceback to Blender's system console -- which an artist
    never opens and an agent never sees. Everything here goes through this helper instead: the status
    bar gets ``code: message`` plus the hint the protocol carries.
    """
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - an operator must report, never traceback
        code = getattr(exc, "code", type(exc).__name__)
        op.report({"ERROR"}, f"KARTIK {label}: {code}: {exc}")
        hint = getattr(exc, "hint", None)
        if hint:
            op.report({"INFO"}, f"KARTIK hint: {hint}")
        detail = getattr(exc, "detail", None)
        if isinstance(detail, list) and detail:
            op.report({"INFO"}, f"KARTIK legal values: {', '.join(str(d) for d in detail[:8])}")
        return None


def _text_block(name, body):
    existing = bpy.data.texts.get(name)
    text = existing or bpy.data.texts.new(name)
    text.clear()
    for line in body:
        text.write(line + "\n")
    return text


# --------------------------------------------------------------------------- state


class KASPreferences(AddonPreferences):
    """Where to find the library when Blender was not started from the repo."""

    bl_idname = __name__

    repo_path: StringProperty(
        name="Repository Path",
        subtype="DIR_PATH",
        default="",
        description="Folder containing the kartik/ package. Leave empty to auto-detect from the "
                    "add-on's own location or the KARTIK_REPO environment variable",
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "repo_path")
        detected = [r for r in _candidate_roots() if os.path.isdir(os.path.join(r, "kartik"))]
        if detected:
            layout.label(text=f"Detected: {detected[0]}", icon="INFO")
        else:
            layout.label(text="No kartik/ package found", icon="ERROR")


class KASSettings(PropertyGroup):
    recipe: EnumProperty(
        name="Recipe",
        description="Procedural scene to build into this file",
        # must match kartik.presets.RECIPES exactly: an enum item the library does not know is a
        # button that only ever produces an error
        items=[("none", "None", ""), ("product_turntable", "Product Turntable", "Studio turntable"),
               ("material_study", "Material Study", "Shader ball grid"),
               ("sci_corridor", "Sci-Fi Corridor", "Corridor set"),
               ("terrain_flyover", "Terrain Flyover", "Procedural terrain + flight path"),
               ("physics_drop", "Physics Drop", "Rigid body fall test")],
        default="none",
    )
    profile: EnumProperty(
        name="Quality",
        description="Render profile (samples + resolution + denoise, planned against the budget)",
        items=[("draft", "Draft", ""), ("preview", "Preview", ""), ("balanced", "Balanced", ""),
               ("high", "High", ""), ("cinema", "Cinema", "")],
        default="preview",
    )
    out_dir: StringProperty(
        name="Output", subtype="DIR_PATH", default="//out/",
        description="Where frames, clips and .blend exports go ('//' is relative to this file)",
    )
    ram_mb: IntProperty(
        name="RAM Budget", min=256, soft_max=65536, default=0,
        description="0 means detect from the machine; otherwise cap the render to this many MB",
    )
    serve_port: IntProperty(name="API Port", min=1024, max=65535, default=8712)
    auto_server: BoolProperty(
        name="Keep API Open", default=True,
        description="Leave the control API running so an agent can drive this Blender session",
    )
    # no options={"READONLY"}: that flag does not exist on StringProperty (the legal ones are
    # HIDDEN / SKIP_SAVE / SKIP_PRESET / ANIMATABLE / ...), and Blender refused to register the
    # whole property group. This one is informational only, so plain is fine.
    last_report: StringProperty(name="Last Result", default="",
                                description="What the last KARTIK operation reported")


# --------------------------------------------------------------------------- operators


class KAS_OT_capabilities(Operator):
    """Dump the machine-readable capability surface into a text block."""

    bl_idname = "kartik.capabilities"
    bl_label = "Export Capabilities"
    bl_description = "Write every command, argument and limit an agent can use"
    bl_options = {"REGISTER"}

    def execute(self, context):
        st = studio()
        if st is None:
            self.report({"ERROR"}, f"KARTIK library unavailable: {_IMPORT_ERROR or 'not found'}")
            return {"CANCELLED"}
        caps = _try(self, "system.capabilities", lambda: st.call("system.capabilities", {"live": True}))
        if caps is None:
            return {"CANCELLED"}
        body = [f"# KARTIK AI STUDIO capabilities  ({time.strftime('%Y-%m-%d %H:%M:%S')})",
                f"# product={caps.get('product')} version={caps.get('version')} "
                f"protocol={caps.get('protocol')}", ""]
        for group in sorted({k.split(".")[0] for k in caps.get("commands", [])}):
            names = [c for c in caps.get("commands", []) if c.startswith(group + ".")]
            body.append(f"[{group}] {', '.join(sorted(names))}")
        body += ["", "# full JSON:", json.dumps(caps, indent=1, default=str)[:400_000]]
        text = _text_block("KARTIK_capabilities.json", body)
        self.report({"INFO"}, f"KARTIK: wrote {len(caps.get('commands', []))} commands to "
                              f"'{text.name}' ({len(body)} lines)")
        return {"FINISHED"}


class KAS_OT_doctor(Operator):
    """Check Blender, devices and the memory budget."""

    bl_idname = "kartik.doctor"
    bl_label = "Run Diagnostics"
    bl_description = "Verify the render backend, GPUs, codecs and budget"
    bl_options = {"REGISTER"}

    def execute(self, context):
        st = studio()
        if st is None:
            self.report({"ERROR"}, f"KARTIK library unavailable: {_IMPORT_ERROR or 'not found'}")
            return {"CANCELLED"}
        rep = _try(self, "system.doctor", st.doctor)
        if rep is None:
            return {"CANCELLED"}
        context.scene.kas.last_report = ("ready" if rep.get("ready") else "not ready")
        _text_block("KARTIK_doctor.json", [json.dumps(rep, indent=1, default=str)])
        level = {"INFO" if rep.get("ready") else "ERROR"}
        engines = ",".join(rep.get("blender", {}).get("engines", []) or ["-"])
        self.report(set(level), f"KARTIK doctor: ready={rep.get('ready')} engines={engines} "
                                f"ram={rep.get('machine', {}).get('ram_total_mb', '?')}MB")
        for warn in (rep.get("warnings") or [])[:4]:
            self.report({"WARNING"}, f"KARTIK: {warn}")
        return {"FINISHED"}


class KAS_OT_capture(Operator):
    """Read this open .blend back into a KARTIK scene document."""

    bl_idname = "kartik.capture"
    bl_label = "Capture Scene"
    bl_description = "Snapshot the live scene (evaluated meshes, lights, cameras, animation) to JSON"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        st = studio()
        if st is None:
            self.report({"ERROR"}, f"KARTIK library unavailable: {_IMPORT_ERROR or 'not found'}")
            return {"CANCELLED"}
        only = ([ob.name for ob in context.selected_objects] if context.selected_objects else None)
        out_path = self._out(context)
        rep = _try(self, "scene.capture",
                   lambda: st.call("scene.capture", {"only": only or [], "save": out_path}))
        if rep is None:
            return {"CANCELLED"}
        cap = rep.get("capture", {})
        # (the command already wrote the document: "save" is one of its arguments)
        self.report({"INFO"}, f"KARTIK wrote {out_path}")
        self.report({"INFO"}, f"KARTIK captured {cap.get('objects')} objects, "
                              f"{cap.get('vertices')} verts, {cap.get('materials')} materials, "
                              f"animation={cap.get('animation')}")
        for lost in (cap.get("unsupported") or [])[:3]:
            self.report({"WARNING"}, f"KARTIK not captured: {lost}")
        context.scene.kas.last_report = f"captured {cap.get('objects')} objects"
        return {"FINISHED"}

    def _out(self, context):
        """Where the captured document goes: next to the .blend, or a temp path if it is unsaved."""
        env = os.environ.get("KARTIK_CAPTURE_PATH")
        if env:
            return bpy.path.abspath(env)
        blend = bpy.data.filepath
        if blend:
            return os.path.splitext(bpy.path.abspath(blend))[0] + ".kartik.json"
        import tempfile

        return os.path.join(tempfile.gettempdir(), "kartik_capture.json")


class KAS_OT_build(Operator):
    """Build a procedural recipe into this file."""

    bl_idname = "kartik.build"
    bl_label = "Build Recipe"
    bl_description = "Generate a scene recipe in place (undoable)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = studio()
        if st is None:
            self.report({"ERROR"}, f"KARTIK library unavailable: {_IMPORT_ERROR or 'not found'}")
            return {"CANCELLED"}
        name = context.scene.kas.recipe
        if name == "none":
            self.report({"ERROR"}, "KARTIK: pick a recipe first")
            return {"CANCELLED"}
        rep = _try(self, f"scene.recipe {name}", lambda: st.build(name))
        if rep is None:
            return {"CANCELLED"}
        self.report({"INFO"}, f"KARTIK built '{name}': {len(st.objects())} objects")
        context.scene.kas.last_report = f"built {name}"
        return {"FINISHED"}


class KAS_OT_render(Operator):
    """Render through the pipeline with the budget planner, as a cancellable modal job."""

    bl_idname = "kartik.render"
    bl_label = "Render"
    bl_description = "Render the scene using the memory-budgeted pipeline"
    bl_options = {"REGISTER"}

    animation: BoolProperty(name="Animation", description="Render the frame range and encode a clip",
                            default=False)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        st = studio()
        if st is None:
            self.report({"ERROR"}, f"KARTIK library unavailable: {_IMPORT_ERROR or 'not found'}")
            return {"CANCELLED"}
        settings = context.scene.kas
        args = {"profile": settings.profile, "out_dir": bpy.path.abspath(settings.out_dir),
                "wait": False}          # the job API is what keeps Blender's UI alive
        if settings.ram_mb:
            args["ram_mb"] = int(settings.ram_mb)
        self._st = st
        self._wm = context.window_manager
        self._t0 = time.time()
        self._job_id = ""
        cmd = "render.animation" if self.animation else "render.still"
        reply = _try(self, cmd, lambda: st.call(cmd, args))
        if reply is None:
            return {"CANCELLED"}
        self._job_id = str((reply or {}).get("id") or (reply.get("result") or {}).get("id") or "")
        if not self._job_id:
            # the backend finished synchronously (a tiny still): nothing to poll
            self._describe({"result": reply})
            return {"FINISHED"}
        total = int((reply.get("result") or {}).get("frames_total") or 1)
        self._wm.progress_begin(0, max(1, total))
        self._timer = self._wm.event_timer_add(0.2, window=context.window)
        self._wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            try:
                self._st.call("job.cancel", {"id": self._job_id})
            except Exception:  # noqa: BLE001 - the cancel is best effort once the user opts out
                pass
            self._cleanup(context)
            self.report({"INFO"}, "KARTIK render cancelled")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        status = _try(self, "job.status", lambda: self._st.call("job.status", {"id": self._job_id}))
        if status is None:
            self._cleanup(context)
            return {"CANCELLED"}
        job = status if isinstance(status, dict) else {}
        done = int(job.get("frames_done") or job.get("progress") or 0)
        total = max(1, int(job.get("frames_total") or 1))
        self._wm.progress_update(min(done, total))
        context.scene.kas.last_report = f"rendering {done}/{total} ({job.get('state', '?')})"
        if job.get("state") in ("done", "failed", "cancelled"):
            self._describe(_try(self, "job.wait",
                                lambda: self._st.call("job.wait", {"id": self._job_id, "timeout": 1}))
                           or {})
            self._cleanup(context)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}

    def _cleanup(self, context):
        try:
            self._wm.progress_end()
            self._wm.event_timer_remove(self._timer)
        except Exception:  # noqa: BLE001 - progress must never be the thing that fails a render
            pass

    def _describe(self, wrapped):
        payload = (wrapped or {}).get("result") or wrapped or {}
        report = payload.get("result") if isinstance(payload.get("result"), dict) else payload
        report = report or {}
        paths = report.get("paths") or [((report.get("still") or {}).get("path"))]
        video = (report.get("video") or {}).get("path")
        peak = report.get("peak_rss_mb") or (report.get("memory") or {}).get("peak_rss_mb")
        secs = time.time() - self._t0
        first = (paths or ["-"])[0] or "-"
        self.report({"INFO"}, f"KARTIK rendered in {secs:.1f}s -> {first}"
                              + (f" (peak {peak}MB RAM)" if peak else ""))
        if video:
            self.report({"INFO"}, f"KARTIK encoded {video}")
        state = report.get("state") or (wrapped or {}).get("error", {}).get("code") if not paths else None
        if state in ("failed", "cancelled"):
            self.report({"ERROR"}, f"KARTIK job {state}: {report.get('error', '')}")


class KAS_OT_export_blend(Operator):
    """Write the .blend the pipeline compiles from the scene document."""

    bl_idname = "kartik.export_blend"
    bl_label = "Export .blend"
    bl_description = "Compile the scene document to a .blend file"
    bl_options = {"REGISTER"}

    def execute(self, context):
        st = studio()
        if st is None:
            self.report({"ERROR"}, f"KARTIK library unavailable: {_IMPORT_ERROR or 'not found'}")
            return {"CANCELLED"}
        out = os.path.join(bpy.path.abspath(context.scene.kas.out_dir),
                           f"{bpy.data.scenes[0].name}.kartik.blend")
        rep = _try(self, "scene.export_blend", lambda: st.call("scene.export_blend", {"path": out}))
        if rep is None:
            return {"CANCELLED"}
        self.report({"INFO"}, f"KARTIK wrote {rep.get('path')} ({rep.get('bytes')} bytes)")
        return {"FINISHED"}


class KAS_OT_serve(Operator):
    """Expose this running Blender session to external agents over HTTP."""

    bl_idname = "kartik.serve"
    bl_label = "Start Control API"
    bl_description = "Serve the command API so an agent can drive the file that is open right here"
    bl_options = {"REGISTER"}

    def execute(self, context):
        st = studio()
        if st is None:
            self.report({"ERROR"}, f"KARTIK library unavailable: {_IMPORT_ERROR or 'not found'}")
            return {"CANCELLED"}
        port = int(context.scene.kas.serve_port)
        srv = _try(self, "control API", lambda: st.serve(host="127.0.0.1", port=port,
                                                          background=True))
        if srv is None:
            return {"CANCELLED"}
        rep = {"ok": True}
        context.scene.kas.last_report = f"API on :{port}"
        self.report({"INFO"}, f"KARTIK control API on http://127.0.0.1:{port} "
                              f"(GET /capabilities, POST /rpc)")
        return {"FINISHED"}


class KAS_OT_stop(Operator):
    """Stop the control API."""

    bl_idname = "kartik.stop"
    bl_label = "Stop Control API"
    bl_options = {"REGISTER"}

    def execute(self, context):
        st = studio()
        if st is None:
            return {"CANCELLED"}
        _try(self, "control API", st.close)
        context.scene.kas.last_report = "API stopped"
        self.report({"INFO"}, "KARTIK control API stopped")
        return {"FINISHED"}


class KAS_PT_panel(Panel):
    """The KARTIK sidebar."""

    bl_label = "KARTIK AI STUDIO"
    bl_idname = "KAS_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "KARTIK"

    def draw(self, context):
        layout = self.layout
        kas_pkg = kas()
        if kas_pkg is None:
            box = layout.box()
            box.label(text="Library not found", icon="ERROR")
            box.label(text="Run ./install.sh, or set")
            box.label(text="KARTIK_REPO to the repo path")
            if _IMPORT_ERROR:
                box.label(text=_IMPORT_ERROR[:44])
            return
        scene = context.scene
        settings = scene.kas
        col = layout.column(align=True)
        col.prop(settings, "recipe")
        col.operator("kartik.build", text="Build Recipe", icon="MESH_CUBE")
        col.operator("kartik.capture", text="Capture This .blend", icon="SNAP_FACE")
        col.operator("kartik.export_blend", text="Export .blend", icon="EXPORT")

        col = layout.column(align=True)
        col.prop(settings, "profile")
        col.prop(settings, "ram_mb")
        col.prop(settings, "out_dir")
        row = col.row(align=True)
        row.operator("kartik.render", text="Render Still", icon="RENDER_STILL").animation = False
        row.operator("kartik.render", text="Render Anim", icon="ANIM").animation = True

        col = layout.column(align=True)
        col.prop(settings, "serve_port")
        col.prop(settings, "auto_server")
        row = col.row(align=True)
        row.operator("kartik.serve", text="Start API", icon="URL")
        row.operator("kartik.stop", text="Stop", icon="CANCEL")

        col = layout.column(align=True)
        col.operator("kartik.doctor", text="Diagnostics", icon="FACED_CORNER")
        col.operator("kartik.capabilities", text="Capabilities", icon="TEXT")
        if settings.last_report:
            layout.label(text=settings.last_report[:44], icon="INFO")
        layout.label(text=f"KAS {getattr(kas_pkg, '__version__', '?')}", icon="BLENDER")


classes = (KASPreferences, KASSettings, KAS_OT_capabilities, KAS_OT_doctor, KAS_OT_capture,
           KAS_OT_build, KAS_OT_render, KAS_OT_export_blend, KAS_OT_serve, KAS_OT_stop, KAS_PT_panel)


def register():
    global _STUDIO, _PATHS_READY, _KAS, _IMPORT_ERROR
    _STUDIO = None
    _PATHS_READY = False
    _KAS = None
    _IMPORT_ERROR = ""
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.kas = PointerProperty(type=KASSettings)


def unregister():
    global _STUDIO
    st = _STUDIO
    if st is not None:
        try:
            st.close()                      # stops the control API this add-on started
        except Exception:  # noqa: BLE001 - unregister must never leave Blender unregistered
            pass
    _STUDIO = None
    try:
        del bpy.types.Scene.kas           # only legal while the class is still registered
    except (AttributeError, RuntimeError):
        pass
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
