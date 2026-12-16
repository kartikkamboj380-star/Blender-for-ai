#!/usr/bin/env bash
# KARTIK AI STUDIO -- first-time setup.
#
# Builds a private venv, installs real Blender as the `bpy` Python package, generates the headless
# stub libraries that make `import bpy` work in a container with no X11/GL/GPU drivers, and compiles
# the native C kernels. Every step is optional-by-design: if bpy cannot be imported the preview
# backend still renders, and if gcc is missing the numpy reference kernels are used.
set -uo pipefail
cd "$(dirname "$0")"

PY_BIN="${PY_BIN:-python3}"
VENV="${VENV:-.venv}"
BPY_VERSION="${BPY_VERSION:-4.2.0}"
NUMPY_VERSION="${NUMPY_VERSION:-1.26.4}"
SKIP_BPY=0
JOBS="$( (nproc 2>/dev/null || echo 2) 2>/dev/null )"

say()  { printf '\033[36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33m !\033[0m %s\n' "$*"; }
ok()   { printf '\033[32m ok\033[0m %s\n' "$*"; }
die()  { printf '\033[31mxx\033[0m %s\n' "$*" >&2; exit 1; }

for arg in "$@"; do
  case "$arg" in
    --skip-bpy) SKIP_BPY=1 ;;
    --help|-h)
      cat <<'USAGE'
usage: ./install.sh [--skip-bpy]

  --skip-bpy   do not install the bpy wheel (uses the built-in preview backend only)

Environment:
  PY_BIN=$PY_BIN           interpreter to build the venv from (default python3)
  BPY_VERSION=4.2.0        Blender-as-a-Python-package version
  KAS_PIP_INDEX=...        alternate pip index URL
PIP_ARGS=--index-url ...   extra pip arguments
USAGE
      exit 0 ;;
  esac
done

# ------------------------------------------------------------------ interpreter
command -v "$PY_BIN" >/dev/null 2>&1 || die "need $PY_BIN (Debian/Ubuntu: apt-get install -y python3-venv python3-dev build-essential)"
"$PY_BIN" - <<'EOF' || die "python is too old: need >= 3.10"
import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)
EOF
ok "python $("$PY_BIN" -c 'import platform;print(platform.python_version())') ($("$PY_BIN" -c 'import sys;print(sys.executable)'))"

# ------------------------------------------------------------------ venv
if [ ! -x "$VENV/bin/python" ]; then
  say "creating virtualenv in $VENV"
  "$PY_BIN" -m venv "$VENV" 2>/dev/null || "$PY_BIN" -m virtualenv "$VENV" || die "could not create a virtualenv"
fi
PIP="$VENV/bin/pip"
PY="$VENV/bin/python"
"$PIP" install --quiet --upgrade pip setuptools wheel >/dev/null 2>&1 || warn "pip upgrade failed (offline?)"

# ------------------------------------------------------------------ deps
# --no-deps is REQUIRED for bpy: its metadata drags in numpy 2.x, which breaks the pinned 1.26
# build our C kernels and the preview rasteriser are compiled/tested against.
if [ "$SKIP_BPY" -eq 0 ]; then
  if "$PY" -c "import bpy" >/dev/null 2>&1; then
    ok "bpy already installed"
  else
    say "installing Blender as a Python package (bpy==$BPY_VERSION, ~520 MB download)"
    "$PIP" install --no-deps "bpy==$BPY_VERSION" ${KAS_PIP_INDEX:+--index-url "$KAS_PIP_INDEX"} \
      || warn "bpy install failed -- falling back to the built-in preview backend"
  fi
  say "installing pinned numpy + optional image deps"
  "$PIP" install "numpy==$NUMPY_VERSION" >/dev/null || die "numpy install failed"
  "$PIP" install pillow >/dev/null 2>&1 || warn "pillow not available (image I/O falls back to Blender)"
  "$PIP" install pytest >/dev/null 2>&1 || true
fi

# ------------------------------------------------------------------ native kernels
say "building native kernels"
./build.sh || warn "native build failed -- using numpy reference kernels (slower, identical output)"

# ------------------------------------------------------------------ headless enablement
# The test has to be "can KARTIK load Blender", not "does a bare import bpy work": in a container
# without libGL/libX*/libcuda the bare import is exactly what *fails*, so guarding on its success
# skipped stub generation forever and the install reported "bpy: no" on a fresh box.
if "$PY" -c "import kartik.bootstrap as B; B.load_bpy()" >/dev/null 2>&1; then
  ok "Blender imports directly (no stub libraries needed)"
else
  say "generating headless stub libraries (needed when libGL/libX*/libcuda are absent)"
  "$PY" scripts/bootstrap/make_stub_libs.py --out vendor/stublibs --probe || \
    warn "stub generation failed"
  if "$PY" -c "import kartik.bootstrap as B; B.load_bpy()" >/dev/null 2>&1; then
    ok "Blender now loads through the stub libraries"
  else
    warn "Blender still will not import: rendering falls back to the built-in preview backend"
  fi
fi

# ------------------------------------------------------------------ verify
say "verifying installation"
"$PY" - <<'EOF' || die "verification failed"
import sys
sys.path.insert(0, ".")
from kartik import bootstrap
from kartik.native_bridge import info

nat = info()
print(f"  native kernels : {'yes' if nat.get('native') else 'numpy fallback'} "
      f"({', '.join(nat.get('features') or [])})")
have = bootstrap.have_blender()
print(f"  bpy (Blender)  : {'yes ' + bootstrap.blender_version() if have else 'no -> preview backend only'}")
if have:
    print(f"  render devices : {bootstrap.devices().get('devices')}")
print(f"  commands       : {len(__import__('kartik.ai.commands', fromlist=['COMMANDS']).COMMANDS)}")
EOF

cat <<EOF

\033[36mKARTIK AI STUDIO is installed.\033[0m

  ./run.sh doctor        verify engines, memory budget, codecs
  ./run.sh demo          build + render + encode a short clip
  ./run.sh serve         AI control API + web interface on :8712

EOF
