#!/usr/bin/env bash
# bs5m_v2 全量：daily 字段 + label（后复权 ref=2021-01-01，2021-2025）
set -euo pipefail

QUANT_ROOT="/home/wzw/Quant"
SCRIPTS="${QUANT_ROOT}/data/fields/bs5m_v2/scripts"
META="${QUANT_ROOT}/data/fields/bs5m_v2/meta"
LABEL_PY="${QUANT_ROOT}/label/compute_label.py"
PIPE_LOG="${META}/compute_pipeline.log"

mkdir -p "${META}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${PIPE_LOG}"; }

cd "${SCRIPTS}"

log "=== bs5m_v2 pipeline start (backward adjust ref=2021-01-01) ==="

log "daily fields: compute_daily_fields.py"
python3 compute_daily_fields.py >> "${META}/compute_daily.log" 2>&1
log "daily fields done"

log "label: compute_label.py --batch bs5m_v2"
python3 "${LABEL_PY}" --batch bs5m_v2 >> "${META}/compute_label.log" 2>&1
log "label done"

log "=== bs5m_v2 pipeline finished ==="
