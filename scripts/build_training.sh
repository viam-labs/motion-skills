#!/usr/bin/env bash
# Assemble the training script package: dist/training/ and dist/motion-skills-training.tar.gz.
set -euo pipefail
cd "$(dirname "$0")/.."
out=dist/training
rm -rf "$out"
mkdir -p "$out/model/skills" "$out/motion_skills"
cp training/setup.py "$out/"
cp training/model/*.py "$out/model/"
cp skills/*.json "$out/model/skills/"
# Only the modules the training path imports: never service, recorder, cloud (they import viam).
for m in __init__ fit dmp skill kinematics dataset; do
  [ -f "src/motion_skills/$m.py" ] && cp "src/motion_skills/$m.py" "$out/motion_skills/"
done
COPYFILE_DISABLE=1 tar -czf dist/motion-skills-training.tar.gz -C "$out" .  # no macOS ._* entries
echo dist/motion-skills-training.tar.gz
