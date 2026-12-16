#!/usr/bin/env bash
# KARTIK AI STUDIO -- build the native C kernels into lib/libkartik_native.so.
#
# This is deliberately a plain shared library loaded with ctypes, *not* a CPython extension: the
# official bpy wheel ships its own libpython and its headers are not installed, so a normal
# `python setup.py build_ext` cannot find Python.h on many systems. ctypes works with any interpreter,
# including Blender's bundled one, and keeps the ABI explicit (kas_abi_version()).
#
# Failure is non-fatal: kartik.native_bridge falls back to numpy reference kernels that produce
# bit-comparable output (verified in tests/test_parity.py).
set -uo pipefail
cd "$(dirname "$0")"

OUT="lib/libkartik_native.so"
SRC="native/kartik_kernels.c"
PY="${PY:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"

# platform: .so / .dylib / .dll
case "$(uname -s)" in
  Darwin) OUT="lib/libkartik_native.dylib"; EXTRA="-Xclang -fopenmp" ;;
  Linux)  EXTRA="-fopenmp" ;;
  *)      EXTRA="" ;;
esac

CC="${CC:-cc}"
command -v "$CC" >/dev/null 2>&1 || CC=gcc
command -v "$CC" >/dev/null 2>&1 || { echo "build.sh: no C compiler found (gcc/clang); skipping native build"; exit 0; }

mkdir -p lib
OPT="${KAS_OPT:--O3 -std=c11 -fPIC -shared -ffast-math -funroll-loops -fno-math-errno}"

echo "build.sh: $CC $OPT -> $OUT"
# shellcheck disable=SC2086
if $CC $OPT $EXTRA -I native -o "$OUT" "$SRC" -lm 2>build.log; then
  :
elif $CC $OPT -I native -o "$OUT" "$SRC" -lm 2>>build.log; then
  echo "build.sh: built without OpenMP (single-threaded kernels)"
else
  echo "build.sh: native build FAILED; numpy reference kernels will be used instead"
  sed -n '1,12p' build.log
  exit 1
fi

SIZE=$(wc -c <"$OUT" | tr -d ' ')
SYMS=$("$PY" - "$OUT" <<'EOF' 2>/dev/null || echo "?"
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.kas_abi_version.restype = ctypes.c_int
lib.kas_features.restype = ctypes.c_uint
f = lib.kas_features()
names = ["fbm","worley","bilateral","boxblur","aces","ggx","openmp","value"]
print(f"abi={lib.kas_abi_version()} features=" + ",".join(n for i, n in enumerate(names) if f & (1 << i)))
EOF
)
echo "build.sh: ok  $OUT (${SIZE} bytes) ${SYMS}"

# also build the CPython extension when headers exist -- `make native` users expect it, and it is a
# pure bonus: setup.py is written to skip cleanly when Python.h is missing.
if "$PY" - <<'EOF' >/dev/null 2>&1
import sysconfig, os, sys
sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")) else 1)
EOF
then
  "$PY" setup.py build_ext --inplace >/dev/null 2>&1 && echo "build.sh: kartik_native CPython extension built too" || true
else
  echo "build.sh: Python.h absent (bpy wheel) -- skipping the CPython extension, ctypes path only"
fi
exit 0
