#!/usr/bin/env python3
"""Build script for KARTIK AI STUDIO's native kernels.

The package is pure Python + optional C: if this build fails (no compiler, unsupported
platform) KARTIK still installs and runs, falling back to numpy reference kernels.
"""
import os
import sys
from setuptools import Extension, setup
from setuptools import find_packages

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = [
    "-O3", "-fno-math-errno", "-funsafe-math-optimizations", "-ffast-math",
    "-funroll-loops", "-std=c11", "-Wall",
]
# OpenMP gives the noise/denoise kernels their speedup; skip cleanly if unsupported.
LIBS = ["m"]
extra = []
try:
    import subprocess
    r = subprocess.run(["gcc", "-fopenmp", "-x", "c", "-", "-o", "/dev/null"],
                       input=b"int main(void){return 0;}", capture_output=True)
    if r.returncode == 0:
        ARCH.append("-fopenmp")
        LIBS.append("gomp")
        extra.append("-fopenmp")
except OSError:
    pass

ext = Extension(
    "kartik_native",
    sources=[os.path.join("native", "kartik_native.c")],
    extra_compile_args=ARCH,
    extra_link_args=extra,
    libraries=LIBS,
)

setup(
    name="kartik-ai-studio-native",
    version="1.0.0",
    description="KARTIK AI STUDIO native performance kernels",
    ext_modules=[ext],
    packages=find_packages(exclude=["tests", "tests.*", "docs", "examples"]),
)
