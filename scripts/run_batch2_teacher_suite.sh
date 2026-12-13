#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${CONFIG:-config/train/rl_teacher.yaml}"
BASE_DIR="data/datasets/dexonomy/native_apex_batch2_1000obj_33types"
TEST_RUN_DIR="${BASE_DIR}/splits/test"
SUMMARY_LOG="logs/batch2_1560it_suite_summary.txt"

mkdir -p logs
: > "$SUMMARY_LOG"

run_one() {
    local tag="$1"
    local recipe="$2"
    local out_dir="${BASE_DIR}/rl_teacher_${tag}_batch2_1560it"
    local eval_dir="${BASE_DIR}/eval_rl_${tag}_batch2_1560it_test"
    local swan_name="batch2_1000obj_${tag}_1560it"

    echo "============================================================" | tee -a "$SUMMARY_LOG"
    echo "[$(date -Is)] START train tag=${tag} recipe=${recipe} config=${CONFIG}" | tee -a "$SUMMARY_LOG"

    uv run --project env/mjlab --locked rysen-data train-rl-teacher \
        --config "$CONFIG" \
        --recipe "$recipe" \
        --out "$out_dir" \
        --swanlab-name "$swan_name"

    echo "[$(date -Is)] DONE train tag=${tag}, running held-out test eval on ${TEST_RUN_DIR}" | tee -a "$SUMMARY_LOG"

    uv run --project env/mjlab --locked rysen-data execute-rl \
        --run-dir "$TEST_RUN_DIR" \
        --checkpoint "${out_dir}/model_final.pt" \
        --out "$eval_dir" \
        --batch-envs 32 \
        --no-619

    python3 - "$tag" "${out_dir}/rl_teacher_meta.json" "${eval_dir}/dataset_summary.json" <<'PY' | tee -a "$SUMMARY_LOG"
import json, sys
from pathlib import Path

tag, meta_p, eval_p = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
ev = json.loads(eval_p.read_text()) if eval_p.exists() else {}
print(
    f"[RESULT {tag}] "
    f"train_eval_100={meta.get('eval_success_100')} "
    f"t0={meta.get('eval_success_t0_100')} "
    f"rsi={meta.get('eval_success_rsi_100')} "
    f"wall_s={meta.get('train_wall_time_s')} | "
    f"test_eval={json.dumps(ev, ensure_ascii=False)[:500]}"
)
PY
}

run_one "mlp" "dexx_geom_only"
run_one "moe6" "dexx_geom_only_moe6"
run_one "mapo6" "dexx_geom_only_mapo6"

echo "[$(date -Is)] ALL 3 MODELS FINISHED." | tee -a "$SUMMARY_LOG"
