"""
build/setup_cython.py
─────────────────────────────────────────────────────────────────────────────
Cython extension build script.

Desktop dev build:
    python build/setup_cython.py build_ext --inplace

Android (python-for-android):
    Add rendering/mesher.pyx to p4a recipe; compiler flags below.

iOS (kivy-ios):
    Use toolchain.py build_ext with the xcode_target flags below.
"""

from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np
import sys
import os

# ─── Compiler flags ────────────────────────────────────────────────────────────

BASE_COMPILE_ARGS = [
    "-O3",
    "-march=native",      # desktop; p4a overrides with -march=armv8-a
    "-ffast-math",        # safe for game code (no NaN checks needed)
    "-funroll-loops",
    "-fomit-frame-pointer",
]

if sys.platform == "linux":
    # Android NDK cross-compile flags (set by p4a recipe automatically)
    if os.environ.get("ANDROID_NDK_HOME"):
        BASE_COMPILE_ARGS = [
            "-O3",
            "-march=armv8-a",
            "-mfpu=neon",         # NEON SIMD for ARM64
            "-ffast-math",
            "-funroll-loops",
            "-fvisibility=hidden",
        ]
elif sys.platform == "darwin":
    # iOS: arm64 only
    BASE_COMPILE_ARGS = [
        "-O3",
        "-arch", "arm64",
        "-miphoneos-version-min=14.0",
        "-ffast-math",
        "-funroll-loops",
    ]

# ─── Extensions ───────────────────────────────────────────────────────────────

extensions = [
    Extension(
        name            = "rendering.mesher",
        sources         = ["rendering/mesher.pyx"],
        include_dirs    = [np.get_include()],
        extra_compile_args = BASE_COMPILE_ARGS,
        language        = "c",
    ),
    # Future: add input/joystick.pyx, network/varint_fast.pyx etc.
]

setup(
    name       = "mcwrapper",
    ext_modules = cythonize(
        extensions,
        compiler_directives = {
            "language_level": 3,
            "boundscheck":    False,
            "wraparound":     False,
            "cdivision":      True,
            "nonecheck":      False,
            "profile":        False,   # set True for cProfile integration
        },
        annotate = True,              # generates .html showing C translation
    ),
)
