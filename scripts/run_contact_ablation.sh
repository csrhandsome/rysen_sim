#!/usr/bin/env bash
# Run from the repository root on 4090 after the batch2 MLP has finished.
set -euo pipefail
base=data/datasets/dexonomy/native_apex_batch2_1000obj_33types
out=${1:-logs/contact_ablation_1560}
v=env/mjlab/.venv/bin
mkdir -p "$out"
for mode in zero full finger contact; do
    args=(--checkpoint "$base/rl_teacher_mlp_batch2_1560it/model_final.pt" --residual-mode "$mode")
    if [[ $mode == zero ]]; then
        args=(--zero-residual)
    fi
    "$v/rysen-data" execute-rl --run-dir "$base/splits/test" --out "$out/$mode" \
        --no-619 --batch-envs 32 --resume "${args[@]}"
done
"$v/python" - "$base/splits/test/dataset_pd" "$out" <<'PY' | tee "$out/paired_summary.txt"
import json
import sys
from pathlib import Path


def results(folder):
    rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text().splitlines()]
    successes = {row["ref_id"]: row["success"] for row in rows}
    if not rows or len(successes) != len(rows):
        raise ValueError(f"Empty or duplicate references in {folder}")
    return successes


pd = results(Path(sys.argv[1]))
for mode in ("zero", "full", "finger", "contact"):
    rl = results(Path(sys.argv[2]) / mode)
    if pd.keys() != rl.keys():
        raise ValueError(f"Unpaired references for {mode}")
    lost = sum(pd[k] and not rl[k] for k in pd)
    rescued = sum(not pd[k] and rl[k] for k in pd)
    print(f"{mode}: success={sum(rl.values())}/{len(pd)} PD_lost={lost} PD_rescued={rescued}")
PY
