import json
import subprocess
import sys
import tarfile
from pathlib import Path

from tests.demos import ROOT, goal_row, npz, samples, write_tabular


def build(tmp_path) -> Path:
    tar = ROOT / subprocess.run([str(ROOT / "scripts" / "build_training.sh")], check=True, capture_output=True,
                                text=True).stdout.strip()
    with tarfile.open(tar) as t:
        names = set(t.getnames())
        t.extractall(tmp_path / "pkg", filter="data")
    for need in ("./setup.py", "./model/training.py", "./model/skills/drawer_open.json",
                 "./model/skills/pick_place.json", "./motion_skills/fit.py", "./motion_skills/dataset.py",
                 "./motion_skills/kinematics.py"):
        assert need in names, need
    assert not any(n.endswith(("service.py", "recorder.py", "cloud.py")) for n in names)
    assert not any(n.endswith(("promp.py", "matcher.py", "reactive_skill.py")) for n in names)
    return tmp_path / "pkg"


def test_package_imports_without_viam(tmp_path):
    pkg = build(tmp_path)
    code = "import sys; sys.modules['viam'] = None; sys.path.insert(0, sys.argv[1]); import model.training"
    subprocess.run([sys.executable, "-I", "-c", code, str(pkg)], check=True)


def test_packaged_wipe_layout_keeps_the_fallback(tmp_path):
    raw = json.loads((build(tmp_path) / "model" / "skills" / "wipe_patch.json").read_text())
    assert next(s for s in raw["segments"] if s["name"] == "approach")["fallback"] == "joint"


def test_package_runs_as_a_module(tmp_path):
    pkg = build(tmp_path)
    rec = npz("drawer")
    goal = goal_row((rec["goal_R"], rec["goal_p"]))
    tab = write_tabular(tmp_path / "tabular.parquet", [(i, samples(rec), goal) for i in ("s1", "s2")])
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "model.training", f"--tabular_data_file={tab}",
                    f"--model_output_directory={out}", "--like='drawer_open'", "--skill=d1"],
                   check=True, cwd=pkg)
    assert sorted(p.name for p in out.iterdir()) == ["model_metrics.json", "report.json", "skill.json"]
