# SPDX-License-Identifier: GPL-2.0-or-later
"""Shared test helpers (imported as ``helpers`` -- tests/ is intentionally not a package)."""

from __future__ import annotations


def add(spec, **kw):
    """Add one object through the same op path an agent uses (no private shortcuts in tests).

    Going through ``apply_ops`` matters: it means every test also exercises the op schema, the name
    uniquifier and the material wiring, instead of poking dataclasses directly and passing while the
    real path is broken.
    """
    kind = kw.pop("kind", "mesh")
    if kind == "mesh":
        op = {"op": "add_primitive", "primitive": kw.pop("primitive", "cube"),
              "params": kw.pop("params", {})}
    else:
        op = {"op": "add_object", "kind": kind}
    op.update({k: v for k, v in kw.items() if v is not None})
    op.setdefault("name", kw.get("name", f"{kind}_new"))
    spec.apply_ops([op])
    return spec.object(op["name"])


def stats_of(scene):
    return scene.stats()
