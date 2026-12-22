"""Custom training job: python3 -m model.training. Averages the dataset's demonstrations into one DMP skill
(the spec: docs/superpowers/specs/2026-12-06-motion-skills-m3-design.md)."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
from viam_training_kit import args as kit_args
from viam_training_kit.metrics import write_model_metrics

from motion_skills.dataset import load
from motion_skills.fit import FitError, combine, prepare
from motion_skills.skill import SkillError

log = logging.getLogger("motion-skills-training")
HERE = Path(__file__).resolve().parent
SKILLS = next(p for p in (HERE / "skills", HERE.parents[1] / "skills") if p.is_dir())
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_output_directory", required=True)
    ap.add_argument("--tabular_data_file", required=True)
    ap.add_argument("--sequences_file")
    ap.add_argument("--binary_data_file")
    ap.add_argument("--like", required=True)
    ap.add_argument("--method", type=kit_args.unquote, choices=["dmp"], default="dmp")
    ap.add_argument("--skill", required=True)
    ap.add_argument("--recorder", default="recorder")
    a, unknown = ap.parse_known_args(argv)
    if unknown:
        log.warning("ignoring arguments %s", unknown)
    a.like, a.skill, a.recorder = (kit_args.unquote(v) for v in (a.like, a.skill, a.recorder))
    return a


def train(tabular: str, out: Path, like_name: str, name: str, recorder: str) -> dict:
    if not NAME.fullmatch(name):
        raise FitError(f"skill must match [A-Za-z0-9_-]{{1,64}}, not {name!r}")
    path = SKILLS / f"{like_name}.json"
    if not NAME.fullmatch(like_name) or not path.is_file():
        raise FitError(f"unknown like {like_name!r}; have {sorted(p.stem for p in SKILLS.glob('*.json'))}")
    like = json.loads(path.read_text())
    t0 = time.perf_counter()
    demos, skipped = load(tabular, recorder)
    parts, used = [], []
    for d in demos:
        try:
            parts.append(prepare(like, d))
            used.append(d.sequence)
        except ValueError as e:  # FitError, SkillError and numpy/DMP value errors: skip this demonstration
            reason = str(e) if isinstance(e, FitError) else f"{type(e).__name__}: {e}"
            skipped.append({"sequence": d.sequence, "reason": reason})
    for s in skipped:
        log.warning("skipped %s: %s", s["sequence"], s["reason"])
    if len(parts) < 2:
        why = "; ".join(f"{s['sequence']}: {s['reason']}" for s in skipped) or "none"
        raise FitError(f"need at least 2 good demonstrations, got {len(parts)}; skipped: {why}")
    skill, segments = combine(like, parts, name, used)
    report = {"skill": name, "like": like_name, "sequences": used, "skipped": skipped, "segments": segments}
    out.mkdir(parents=True, exist_ok=True)
    (out / "skill.json").write_text(json.dumps(skill, indent=1))
    report["fit_s"] = time.perf_counter() - t0
    (out / "report.json").write_text(json.dumps(report, indent=1))
    rows = [{"fit_error_mm": float(np.mean(s["fit_error_mm"])) if s.get("fit_error_mm") else None,
             "spread_mm": s.get("spread_mm")} for s in segments]
    # The kit drops None: fit_error_mm lists dmp segments, spread_mm goal- and via-frame segments, in layout order.
    write_model_metrics(out, rows, ("fit_error_mm", "spread_mm"))
    return report


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log.info("CPU-only job: DMP fitting is numpy, no GPU needed")
    a = parse(argv)
    try:
        report = train(a.tabular_data_file, Path(a.model_output_directory), a.like, a.skill, a.recorder)
    except (FitError, SkillError) as e:
        log.error("training failed: %s", e)
        return 1
    for s in report["segments"]:
        log.info("%s: %s", s["name"], {k: v for k, v in s.items() if k != "name"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
