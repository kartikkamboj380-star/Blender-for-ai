#!/usr/bin/env python3
"""Generate headless stub shared libraries so the official ``bpy`` wheel can be
imported inside containers/sandboxes that have no X11, OpenGL or GPU drivers.

Rationale
---------
``bpy`` (the embeddable Blender distribution shipped on PyPI) is linked against
the same shared objects as the desktop Blender binary: ``libGL``, ``libGLX``,
``libXi``, ``libXrender``, ``libSM``/``libICE``/``libXt`` (session management),
``libxkbcommon`` (keyboard), plus the optional ``libcuda``/``libamdhip64``/
``libze_loader`` GPU backends.

None of those code paths are reached when Blender runs in ``--background`` mode
with a CPU render device, but the *dynamic loader* still has to resolve every
symbol referenced by the library graph (``libusd_ms.so`` etc. are loaded with
RTLD_NOW).  We therefore create empty libraries that provide the SONAMEs and the
referenced symbols as no-ops.  If a real system library is present we never
shadow it, and ``kartik.doctor`` reports which stubs are in use so GPU/EEVEE
work is clearly flagged as unavailable rather than silently degraded.

Usage:
    python3 scripts/bootstrap/make_stub_libs.py [--out vendor/stublibs] [--probe]

``--probe`` additionally runs iterative ``import bpy`` attempts, harvesting
every reported undefined symbol until the import succeeds.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import textwrap

# SONAMEs that Blender links against but never calls in background/CPU mode.
STUB_LIBS = [
    "libGL.so.1",
    "libGLX.so.0",
    "libOpenGL.so.0",
    "libGLESv2.so.2",
    "libEGL.so.1",
    "libXfixes.so.3",
    "libXi.so.6",
    "libXrender.so.1",
    "libXt.so.6",
    "libXxf86vm.so.1",
    "libxkbcommon.so.0",
    "libICE.so.6",
    "libSM.so.6",
    "libcuda.so.1",
    "libnvidia-ml.so.1",
    "libamdhip64.so.6",
    "libze_loader.so.1",
]

# Broad pre-seeded symbol families.  A wrong prototype is harmless: we only need
# the *link-time* name to exist, and nothing here is ever invoked in a working
# KARTIK render (guarded by kartik.doctor / KARTIK_ALLOW_STUB_GL).
GL_SYMBOLS = """
glAccum glAlphaFunc glAreTexturesResident glArrayElement glAttachShader
glBegin glBindAttribLocation glBindBuffer glBindBufferBase glBindBufferRange
glBindFramebuffer glBindRenderbuffer glBindTexture glBindTransformFeedback
glBindVertexArray glBindVarying glBitmap glBlendEquation glBlendEquationSeparate
glBlendFunc glBlendFuncSeparate glBlitFramebuffer glBufferData glCallLists
glCheckFramebufferStatus glClear glClearColor glClearDepth glClearStencil
glClientActiveTexture glClipPlane glColor3f glColor4f glColorMask glColorPointer
glCompileShader glCompressedTexImage2D glCompressedTexSubImage2D glCopyTexImage2D
glCopyTexSubImage2D glCreateProgram glCreateShader glCullFace glDeleteBuffers
glDeleteFramebuffers glDeleteProgram glDeleteRenderbuffers glDeleteShader
glDeleteTextures glDeleteTransformFeedbacks glDeleteVertexArrays glDepthFunc
glDepthMask glDepthRange glDetachShader glDisable glDisableClientState
glDisableVertexAttribArray glDrawArrays glDrawBuffer glDrawBuffers
glDrawElements glDrawPixels glDrawTransformFeedback glEnable glEnableAttribArray
glEnableClientState glEnableVertexAttribArray glEnd glEndQuery glEvalCoord1f
glEvalMesh1 glEvalPoint1 glFogf glFogi glFogfv glFogv glFrontFace glFrustum
glGenBuffers glGenFramebuffers glGenLists glGenQueries glGenRenderbuffers
glGenTextures glGenTransformFeedbacks glGenVertexArrays glGenerateMipmap
glGetActiveAttrib glGetActiveUniform glGetBooleanv glGetBufferParameteriv
glGetDoublev glGetError glGetFloatv glGetIntegerv glGetLightfv glGetMapfv
glGetMaterialfv glGetProgramInfoLog glGetProgramiv glGetQueryiv glGetShaderInfoLog
glGetShaderiv glGetString glGetTexEnviv glGetTexLevelParameterfv
glGetTexParameterfv glGetTexParameteriv glGetUniformfv glGetUniformiv
glGetUniformLocation glGetVariantBooleanvEXT glGetVertexAttribfv
glGetVertexAttribiv glHint glIsEnabled glIsTexture glLightModelf glLightModelfv
glLightf glLightfv glLineStipple glLineWidth glLinkProgram glListBase glLoadIdentity
glLoadMatrixf glLogicOp glMap1f glMapGrid1f glMaterialf glMaterialfv glMatrixMode
glMultMatrixf glMultiDrawArrays glNewList glNormal3f glNormalPointer glOrtho
glPassThrough glPixelStorei glPixelTransferf glPixelZoom glPointSize glPolygonMode
glPolygonOffset glPolygonStipple glPopAttrib glPopMatrix glPushAttrib glPushClientAttrib
glPushMatrix glReadBuffer glReadPixels glRectf glRenderbufferStorage glRenderMode
glRotatef glSampleCoverage glScalef glScissor glSecondaryColorPointer glSelectBuffer
glShadeModel glShaderSource glStencilFunc glStencilMask glStencilOp
glTexCoordPointer glTexEnvf glTexEnvfv glTexEnvi glTexGenfv glTexImage1D
glTexImage2D glTexImage3D glTexParameterf glTexParameterfv glTexParameteri
glTexParameteriv glTexSubImage1D glTexSubImage2D glTexSubImage3D glTransformFeedbackVaryings
glTranslated glTranslatef glUniform1f glUniform1fv glUniform1i glUniform1iv
glUniform2f glUniform2fv glUniform2i glUniform2iv glUniform3f glUniform3fv
glUniform3i glUniform3iv glUniform4f glUniform4fv glUniform4i glUniform4iv
glUniformMatrix2fv glUniformMatrix3fv glUniformMatrix4fv glUnmountMatrix4fv
glUpdateMapping glUseShaderProgramEXT glValidateProgram glVertex2f glVertex3f
glVertexAttrib1f glVertexAttribPointer glVertexPointer glViewport
glXChooseVisual glXCreateContext glXDestroyContext glXGetCurrentContext
glXGetProcAddress glXGetProcAddressARB glXMakeCurrent glXQueryVersion
glXSwapBuffers glXDestroyGLXPixmap glXCreateGLXPixmap glXChooseFBConfig
glXGetFBConfigAttrib glXGetVisualFromFBConfig eglGetProcAddress eglQueryString
eglGetCurrentDisplay eglMakeCurrent eglInitialize eglChooseConfig
XkbKeycodeToKeysym XkbKeysymToModifiers XkbFreeKeyboard XkbGetMap
SMCOpen SMCClose SMClientToConnectionNumber ICEConnectionNumber
glXIsDirect glXQueryExtensionsString glewInit glewGetErrorString glewGetProcAddress
"""

SM_EXTRA = """
XtAppInitialize XtToolkitInitialize XtCreateApplicationContext XtOpenDisplay
XtAppCreateShell XtAddEventHandler XtRemoveAllEventHandler XtDestroyWidget
XtSetValues XtGetValues XtAppMainLoop XtNextEvent XtDispatchEvent
"""

# Function bodies: one generic no-op per symbol.  Returning 0/NULL covers both
# integer and pointer signatures under SysV AMD64 for our purposes.
BODY = "void {sym}(void) {{ (void)0; }}"


def _clobber(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def generate(out_dir: str, extra_symbols: list[str]) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    all_syms = sorted(
        set(GL_SYMBOLS.split()) | set(SM_EXTRA.split()) | set(extra_symbols)
    )
    c_file = os.path.join(out_dir, "kartik_stub.c")
    with open(c_file, "w") as fh:
        fh.write("/* Generated by scripts/bootstrap/make_stub_libs.py -- do not edit. */\n")
        fh.write("#include <stddef.h>\n")
        for s in all_syms:
            fh.write(f"void {s}(void) {{ (void)0; }}\n")
    built = []
    for lib in STUB_LIBS:
        target = os.path.join(out_dir, lib)
        cmd = [
            "gcc", "-shared", "-fPIC", "-O1",
            "-o", target, "-Wl,-soname," + lib, c_file,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(f"stub build failed for {lib}: {r.stderr[:400]}\n")
        else:
            built.append(lib)
    with open(os.path.join(out_dir, "SYMBOLS.txt"), "w") as fh:
        fh.write("\n".join(all_syms) + "\n")
    return built


def _bpy_dirs() -> tuple[str, str]:
    site = subprocess.run(
        [sys.executable, "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
        capture_output=True, text=True,
    ).stdout.strip()
    bpy_dir = os.path.join(site, "bpy")
    lib_dir = os.path.join(bpy_dir, "lib")
    if os.path.isdir(bpy_dir):
        for d in sorted(os.listdir(bpy_dir)):
            if re.fullmatch(r"\d+\.\d+", d) and os.path.isdir(os.path.join(bpy_dir, d, "lib")):
                lib_dir = os.path.join(bpy_dir, d, "lib")
                break
    return bpy_dir, lib_dir


def harvest_ldd(out_dir: str, known: list[str]) -> list[str]:
    """Use ``ldd -r`` to collect *every* undefined symbol in one pass.

    Resolving the whole graph at once converges in a single round instead of one
    symbol per ``import bpy`` attempt (which costs ~10 s each).
    """
    bpy_dir, lib_dir = _bpy_dirs()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{out_dir}:{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    targets = [os.path.join(bpy_dir, "__init__.so")]
    if os.path.isdir(lib_dir):
        targets += [
            os.path.join(lib_dir, f)
            for f in sorted(os.listdir(lib_dir))
            if f.endswith((".so", ".so.1", ".so.6")) and os.path.isfile(os.path.join(lib_dir, f))
        ]
    found: list[str] = []
    for t in targets:
        try:
            r = subprocess.run(
                ["ldd", "-r", "-d", t], capture_output=True, text=True, env=env, timeout=180
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        blob = (r.stdout or "") + (r.stderr or "")
        for m in re.finditer(r"undefined symbol: ([A-Za-z0-9_]+)", blob):
            s = m.group(1)
            if s not in found and s not in known:
                found.append(s)
    return found


def probe(out_dir: str, max_rounds: int = 40) -> bool:
    """Harvest undefined symbols (bulk via ldd, then one-by-one) until import works."""
    bpy_dir, lib_dir = _bpy_dirs()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{out_dir}:{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["KARTIK_STUB_PROBE"] = "1"
    generate(out_dir, [])
    extras: list[str] = harvest_ldd(out_dir, [])
    if extras:
        print(f"[stub] ldd bulk harvest: {len(extras)} undefined symbols")
    for round_no in range(max_rounds):
        generate(out_dir, extras)
        r = subprocess.run(
            [sys.executable, "-c", "import bpy; print('VERSION', bpy.app.version_string)"],
            capture_output=True, text=True, env=env, timeout=300,
        )
        out = (r.stdout or "") + (r.stderr or "")
        if r.returncode == 0:
            print(out.strip()[-400:])
            print(f"[stub] import bpy OK after {len(extras)} harvested symbols")
            return True
        m = re.search(r"undefined symbol: ([A-Za-z0-9_]+)", out)
        if not m:
            print(out[-1500:])
            print("[stub] failed for a reason other than an undefined symbol")
            return False
        sym = m.group(1)
        if sym in extras:
            print(f"[stub] stuck on symbol {sym}")
            return False
        print(f"[stub] harvesting undefined symbol: {sym}")
        extras.append(sym)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="vendor/stublibs")
    ap.add_argument("--probe", action="store_true", help="iterate import bpy until clean")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    if args.probe:
        return 0 if probe(out) else 1
    built = generate(out, [])
    print(f"[stub] wrote {len(built)} stub libraries to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
