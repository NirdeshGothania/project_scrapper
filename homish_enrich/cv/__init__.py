"""
Deterministic floor-plan redraw without generative AI (PLAN_cv_floorplan_redraw.md).

    from homish_enrich.cv import redraw, rerender, Scene
    res = redraw(src_bytes, plan_context, cfg, builder="Prestige Group", brands=[...])

Stages: S0 normalise -> S1 colour layers -> S2 junk -> S3 walls -> S4/S5 windows + doors -> S6 rooms
-> S7 text -> S8 fixtures -> S9 symbols -> S10 scale -> S11 render (PNG + SVG) -> S12 QA.
"""

from .pipeline import ENGINE_VERSION, CvResult, redraw, rerender  # noqa: F401
from .scene import Scene  # noqa: F401
