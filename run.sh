#!/usr/bin/env bash
# KARTIK AI STUDIO -- the single entry point for everything a user or an agent can ask for.
#
#   ./run.sh doctor            verify Blender, engines, memory, codecs
#   ./run.sh demo              build + render + encode a short cinematic clip
#   ./run.sh serve [--port N]  AI control API + web interface
#   ./run.sh stdio             JSON-lines protocol on stdin/stdout (Blender add-on uses this)
#   ./run.sh caps --schema     the capability document an agent reads first
#   ./run.sh call <cmd> k=v    one protocol command
#   ./run.sh script file.kas   a command script
#   ./run.sh test              the pytest suite
#   ./run.sh install|build     bootstrap helpers
#
# It exists so that "how do I run this" has one answer, and so the interpreter/venv decision is made
# once instead of in every script.
set -uo pipefail
cd "$(dirname "$0")"

VENV="${VENV:-.venv}"
if [ -x "$VENV/bin/python" ]; then
  PY="$VENV/bin/python"
else
  PY="${PY_BIN:-python3}"
  echo "run.sh: no $VENV -- using $PY. Run ./install.sh for the supported setup." >&2
fi

# Blender's own python works too: KAS_PATH lets an embedded add-on point at this checkout.
export PYTHONPATH="${KAS_PATH:-$PWD}:${PYTHONPATH:-}"
export KAS_PORT="${KAS_PORT:-8712}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$( (nproc 2>/dev/null || echo 2) 2>/dev/null)}"
# headless by default; bpy must never try to open a display
export PYTHONUNBUFFERED=1
export KAS_HEADLESS=1

cmd="${1:-help}"
[ $# -gt 0 ] && shift || true

case "$cmd" in
  install)  exec ./install.sh "$@" ;;
  build)    exec ./build.sh "$@" ;;
  stubs)    exec "$PY" scripts/bootstrap/make_stub_libs.py --out vendor/stublibs --probe ;;
  test)     exec "$PY" -m pytest -q "${@:---quick}" ;;
  lint)     exec "$PY" -m ruff check kartik tests 2>/dev/null || exec "$PY" -m pyflakes kartik ;;
  serve)    exec "$PY" -m kartik.cli serve "$@" ;;
  stdio)    exec "$PY" -m kartik.cli stdio "$@" ;;
  doctor)   exec "$PY" -m kartik.cli doctor "$@" ;;
  caps)     exec "$PY" -m kartik.cli caps "$@" ;;
  call)     exec "$PY" -m kartik.cli call "$@" ;;
  build-scene) exec "$PY" -m kartik.cli build "$@" ;;
  render)   exec "$PY" -m kartik.cli render "$@" ;;
  script)   exec "$PY" -m kartik.cli script "$@" ;;
  batch)    exec "$PY" -m kartik.cli batch "$@" ;;
  jobs)     exec "$PY" -m kartik.cli jobs "$@" ;;
  demo)     exec "$PY" -m kartik.cli demo "$@" ;;
  blender-addon)
    echo "installing the add-on into Blender's user scripts..."
    exec "$PY" scripts/install_addon.py ;;
  help | --help | -h | "")
    sed -n '3,15p' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "interpreter: $PY"
    "$PY" -c "import kartik, sys; print('kartik:', kartik.__file__)" 2>/dev/null || echo "kartik: import failed"
    ;;
  *)
    echo "run.sh: unknown command '$cmd'" >&2
    sed -n '3,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
