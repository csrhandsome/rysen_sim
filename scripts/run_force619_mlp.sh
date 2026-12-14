#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
v=env/mjlab/.venv/bin
base=data/datasets/dexonomy/native_apex_batch2_1000obj_33types
cfg=config/train/rl_teacher_force619.yaml
mkdir -p logs
for dim in 16 22; do
    mode=contact
    if [[ $dim == 22 ]]; then mode=contact22; fi
    name=batch2_mlp_force619_${dim}d_1560it
    train="$base/rl_teacher_$name"
    test_dir="$base/eval_rl_${name}_test"
    if [[ -e $train || -e $test_dir ]]; then echo "Output exists: $name"; exit 1; fi
    echo "$(date -Is) train $name"
    "$v/rysen-data" train-rl-teacher --config "$cfg" --residual-mode "$mode" \
        --out "$train" --swanlab-name "$name" > "logs/$name.log" 2>&1
    echo "$(date -Is) eval $name"
    "$v/rysen-data" execute-rl --run-dir "$base/splits/test" --checkpoint "$train/model_final.pt" \
        --out "$test_dir" --batch-envs 32 > "logs/${name}_eval.log" 2>&1
    "$v/python" - "$test_dir/dataset_summary.json" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
print({k: result[k] for k in ("num_episodes", "num_success", "success_rate")})
PY
done
