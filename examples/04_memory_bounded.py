#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Example 04 -- what the memory budget actually decides.

Run:  .venv/bin/python examples/04_memory_bounded.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kartik import memory as MEM  # noqa: E402
from kartik import streaming as STR  # noqa: E402
from kartik.errors import MemoryBudgetError  # noqa: E402
from kartik.presets import scene_recipe  # noqa: E402

SPEC = scene_recipe("terrain_flyover")
FIELDS = ("engine", "pixels", "samples", "resolution", "tile_pixels", "chunk_frames", "denoise",
          "threads", "persistent_data")


def main() -> int:
    machine = MEM.detect_machine()
    print(f"machine: {machine.cores} cores / {machine.threads} threads, "
          f"{MEM.fmt_mb(machine.ram_available_mb * MEM.MB)} free of {MEM.fmt_mb(machine.ram_total_mb * MEM.MB)}, "
          f"cgroup={MEM.fmt_mb(machine.cgroup_limit_mb * MEM.MB) if machine.cgroup_limit_mb else 'none'}, "
          f"GPUs={len(machine.gpus)} ({MEM.fmt_mb(machine.gpu_memory_total_mb * MEM.MB) if machine.gpu_memory_total_mb else 'none'}), "
          f"WSL={machine.is_wsl}")
    print(f"effective RAM budget: {MEM.fmt_mb(machine.effective_ram_mb * MEM.MB)}")

    for ram in (1024, 4096, 16384):
        plan = MEM.plan(SPEC, MEM.Budget(ram_mb=ram, vram_mb=0))
        print(f"  budget {ram:5d}MB -> " + " ".join(f"{k}={plan[k]}" for k in FIELDS))

    fast = MEM.plan(SPEC, MEM.Budget(ram_mb=4096), target_seconds_per_frame=1.0)
    print(f"  1s/frame deadline -> samples={fast['samples']} denoise={fast['denoise']} "
          f"(samples are bought back by the denoiser)")

    plan = MEM.plan(SPEC, MEM.Budget(ram_mb=4096))
    args = MEM.blender_memory_args(plan)
    print("  bpy settings derived from that plan:")
    for key, value in args.items():
        print(f"     {key} = {value}")

    # the ledger refuses rather than degrading silently
    budget = MEM.Budget(ram_mb=2048, vram_mb=0)
    budget.reserve("geometry", 1200)
    print(f"\nledger: reserved={budget.snapshot()['ram_reserved_mb']}MB "
          f"available={budget.available_ram_mb()}MB")
    print(f"fits 300MB? {budget.fits(300)}  fits 4GB? {budget.fits(4096)}")
    budget.reserve("geometry", 300)              # re-planning a tag replaces, never adds
    print(f"after re-reserving 'geometry' to 300MB: reserved={budget.snapshot()['ram_reserved_mb']}MB")
    try:
        budget.reserve("whole_scene", 4096)
    except MemoryBudgetError as exc:
        print(f"refused: {exc}")
        print(f"  hint: {exc.hint}")
    budget.release("geometry")
    budget.reserve("whole_scene", 1000)
    print(f"after release: reserved={budget.snapshot()['ram_reserved_mb']}MB "
          f"available={budget.available_ram_mb()}MB")

    # streaming: a 4K texture costs one mip level in a 640x360 preview, not 32 MB
    stream = STR.AssetStream(budget_mb=32, cache_dir=str(Path("out/examples/04/cache")))
    levels = stream.mip_chain("brick", np.zeros((1024, 1024, 4), np.float32), max_mip=5)
    print(f"\nmip chain: {[tuple(h.data.shape) for h in levels]}")
    print(f"required level for a 640x360 output: "
          f"{STR.AssetStream.required_mip(1024, 1024, 640 * 360)}")
    print(f"resident after chain: {MEM.fmt_mb(stream.resident_bytes)} of {MEM.fmt_mb(32 * MEM.MB)}")
    print("stream report:", stream.report())
    stream.trim_to(4)
    print(f"after trim_to(4MB): {MEM.fmt_mb(stream.resident_bytes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
