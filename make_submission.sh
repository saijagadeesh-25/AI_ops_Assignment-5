#!/usr/bin/env bash
# make_submission.sh -- builds Module4_DA24B013.zip in the layout from section 7 of the brief.
# Run AFTER run_all.sh. Leaves out model files, databases, logs and caches (they are regenerated).
set -euo pipefail
cd "$(dirname "$0")"
NAME=Module4_DA24B013
for f in REPORT.md partA/loadtest_results.json partB/gate_output.txt partB/shadow_output.txt partC/verify_output.txt; do
  [ -f "$f" ] || { echo "missing $f - run 'bash run_all.sh' first"; exit 1; }
done
rm -rf "/tmp/$NAME" "$NAME.zip"; mkdir -p "/tmp/$NAME"
cp REPORT.md README.md requirements.txt run_all.sh make_report.py make_submission.sh eta_data.py load_test.py machine.json "/tmp/$NAME/"
for d in partA partB partC partD; do
  mkdir -p "/tmp/$NAME/$d"
  find "$d" -maxdepth 1 -type f \( -name "*.py" -o -name "*.txt" -o -name "*.json" \) -exec cp {} "/tmp/$NAME/$d/" \;
done
(cd /tmp && zip -qr "$OLDPWD/$NAME.zip" "$NAME")
rm -rf "/tmp/$NAME"
unzip -l "$NAME.zip"
echo "Created $NAME.zip"
