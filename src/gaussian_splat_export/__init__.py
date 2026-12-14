# SPDX-License-Identifier: GPL-3.0-or-later
"""Gaussian Splat Export: write Blender 5.3 Gaussian splats to .ply and .sog, import .sog."""

# Reload pattern from https://developer.blender.org/docs/handbook/extensions/addon_dev_setup/#reloading-scripts
_needs_reload = "bpy" in locals()

import bpy  # noqa: E402,F401

from . import (  # noqa: E402
    splat_math,
    splat_data,
    ply_io,
    quantize,
    sog_io,
    operators,
)

if _needs_reload:
    import importlib

    # Dependencies first, so each module picks up the reloaded ones it imports from.
    splat_math = importlib.reload(splat_math)
    splat_data = importlib.reload(splat_data)
    ply_io = importlib.reload(ply_io)
    quantize = importlib.reload(quantize)
    sog_io = importlib.reload(sog_io)
    operators = importlib.reload(operators)


def register():
    operators.register()


def unregister():
    operators.unregister()
