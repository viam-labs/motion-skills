"""Custom training job: python3 -m model.training. Spike version: read the tabular Parquet, log its shape,
write the like skill unchanged. Task 6 replaces the body with the averaging pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from viam_training_kit import args as kit_args
from viam_training_kit.metrics import write_model_metrics

log = logging.getLogger("motion-skills-training")
HERE = Path(__file__).resolve().parent
SKILLS = next(p for p in (HERE / "skills", HERE.parents[1] / "skills") if p.is_dir())


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_output_directory", required=True)
    ap.add_argument("--tabular_data_file", required=True)
    ap.add_argument("--sequences_file")
    ap.add_argument("--binary_data_file")
    ap.add_argument("--like", required=True)
    ap.add_argument("--skill", required=True)
    ap.add_argument("--recorder", default="recorder")
    a, unknown = ap.parse_known_args(argv)
    if unknown:
        log.warning("ignoring arguments %s", unknown)
    a.like, a.skill, a.recorder = (kit_args.unquote(v) for v in (a.like, a.skill, a.recorder))
    return a


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log.info("CPU-only job: DMP fitting is numpy, no GPU needed")
    a = parse(argv)
    import pyarrow.parquet as pq

    table = pq.read_table(a.tabular_data_file)
    log.info("tabular schema: %s", table.schema)
    rows = table.to_pylist()
    log.info("rows: %d; by component: %s", len(rows), Counter(r.get("component_name") for r in rows))
    if rows:
        log.info("first row: %s", {k: (str(v)[:300]) for k, v in rows[0].items()})
    out = Path(a.model_output_directory)
    out.mkdir(parents=True, exist_ok=True)
    like = json.loads((SKILLS / f"{a.like}.json").read_text())
    (out / "skill.json").write_text(json.dumps({**like, "name": a.skill}, indent=1))
    (out / "report.json").write_text(json.dumps({"rows": len(rows)}))
    write_model_metrics(out, [{"rows": len(rows)}], ("rows",))
    return 0


if __name__ == "__main__":
    sys.exit(main())
