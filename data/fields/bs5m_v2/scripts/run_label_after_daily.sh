#!/usr/bin/env bash
# 等待已有 daily 任务结束后跑 label；若 daily 未在跑则先跑 daily 再 label
set -euo pipefail

QUANT_ROOT="/home/wzw/Quant"
META="${QUANT_ROOT}/data/fields/bs5m_v2/meta"
LABEL_PY="${QUANT_ROOT}/label/compute_label.py"
PIPE_LOG="${META}/compute_pipeline.log"

mkdir -p "${META}"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${PIPE_LOG}"; }

wait_daily() {
  while pgrep -f "python3 compute_daily_fields.py" >/dev/null 2>&1; do
    n=$(ls "${QUANT_ROOT}/data/fields/bs5m_v2/meta/adjust_factors" 2>/dev/null | wc -l)
    log "waiting for daily job... adjust_factors_cached=${n}"
    sleep 60
  done
}

if pgrep -f "python3 compute_daily_fields.py" >/dev/null 2>&1; then
  log "daily already running, will run label after it finishes"
  wait_daily
else
  log "no daily running, starting full pipeline"
  exec "${QUANT_ROOT}/data/fields/bs5m_v2/scripts/run_compute.sh"
fi

log "label: compute_label.py --batch bs5m_v2"
python3 "${LABEL_PY}" --batch bs5m_v2 >> "${META}/compute_label.log" 2>&1
log "label done"
log "=== bs5m_v2 pipeline finished ==="
