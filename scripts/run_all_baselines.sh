#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/run_all_baselines.sh [options]

One-click runner for descriptor extraction + protocol evaluation across baselines.

Options:
  --baselines LIST             Comma-separated: minkloc3d,transloc3d,casspr,all (default: all)
  --protocol PATH              Protocol YAML path (default: protocols/cross_dataset.yaml)
  --manifest_db PATH           DB manifest path (default: data/mulran/manifest_db.json)
  --manifest_q PATH            Query manifest path (default: data/mulran/manifest_q.json)
  --descriptors_dir PATH       Descriptor output root (default: runs/descriptors)
  --device {auto,cpu,cuda}     Inference device (default: auto)
  --batch_size INT             Inference batch size (default: 8)
  --num_points INT             Point count per frame (default: 4096)
  --quantization_size FLOAT    Sparse quantization size (default: 0.01)
  --fp16                       Enable fp16 for extract_desc

  --repo_minkloc3d PATH        MinkLoc3D repo root (default: ../MinkLoc3D)
  --repo_transloc3d PATH       TransLoc3D repo root (default: ../TransLoc3D)
  --repo_casspr PATH           CASSPR repo root (default: ../CASSPR)

  --ckpt_minkloc3d PATH        MinkLoc3D checkpoint path
  --ckpt_transloc3d PATH       TransLoc3D checkpoint path
  --ckpt_casspr PATH           CASSPR checkpoint path

  --trans_config PATH          TransLoc3D config path (optional)
  --trans_model_config PATH    TransLoc3D model config path (optional)

  --casspr_config PATH         CASSPR config path (optional)
  --casspr_model_config PATH   CASSPR model config path (optional)

  --run_prefix STR             Prefix for run_name (default: cross_dataset)
  --skip_eval                  Only extract descriptors, skip protocol evaluation
  -h, --help                   Show this help

Examples:
  scripts/run_all_baselines.sh \
    --baselines minkloc3d \
    --ckpt_minkloc3d ../MinkLoc3D/weights/minkloc3d_baseline.pth

  scripts/run_all_baselines.sh \
    --baselines transloc3d,casspr \
    --ckpt_transloc3d /path/to/trans.ckpt \
    --ckpt_casspr /path/to/casspr.ckpt \
    --casspr_config ../CASSPR/config/config_oxford.txt \
    --casspr_model_config ../CASSPR/config/model_config_oxford.txt
EOF
}

log() {
  echo "[run_all] $*"
}

err() {
  echo "[run_all][ERROR] $*" >&2
}

require_file() {
  local p="$1"
  local name="$2"
  if [[ ! -f "$p" ]]; then
    err "$name not found: $p"
    exit 1
  fi
}

require_dir() {
  local p="$1"
  local name="$2"
  if [[ ! -d "$p" ]]; then
    err "$name not found: $p"
    exit 1
  fi
}

BASELINES="all"
PROTOCOL="protocols/cross_dataset.yaml"
MANIFEST_DB="data/mulran/manifest_db.json"
MANIFEST_Q="data/mulran/manifest_q.json"
DESCRIPTORS_DIR="runs/descriptors"
DEVICE="auto"
BATCH_SIZE=8
NUM_POINTS=4096
QUANTIZATION_SIZE=0.01
USE_FP16=0

REPO_MINKLOC3D="../MinkLoc3D"
REPO_TRANSLOC3D="../TransLoc3D"
REPO_CASSPR="../CASSPR"

CKPT_MINKLOC3D=""
CKPT_TRANSLOC3D=""
CKPT_CASSPR=""

TRANS_CONFIG=""
TRANS_MODEL_CONFIG=""

CASSPR_CONFIG=""
CASSPR_MODEL_CONFIG=""

RUN_PREFIX="cross_dataset"
SKIP_EVAL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --baselines) BASELINES="$2"; shift 2 ;;
    --protocol) PROTOCOL="$2"; shift 2 ;;
    --manifest_db) MANIFEST_DB="$2"; shift 2 ;;
    --manifest_q) MANIFEST_Q="$2"; shift 2 ;;
    --descriptors_dir) DESCRIPTORS_DIR="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --batch_size) BATCH_SIZE="$2"; shift 2 ;;
    --num_points) NUM_POINTS="$2"; shift 2 ;;
    --quantization_size) QUANTIZATION_SIZE="$2"; shift 2 ;;
    --fp16) USE_FP16=1; shift ;;

    --repo_minkloc3d) REPO_MINKLOC3D="$2"; shift 2 ;;
    --repo_transloc3d) REPO_TRANSLOC3D="$2"; shift 2 ;;
    --repo_casspr) REPO_CASSPR="$2"; shift 2 ;;

    --ckpt_minkloc3d) CKPT_MINKLOC3D="$2"; shift 2 ;;
    --ckpt_transloc3d) CKPT_TRANSLOC3D="$2"; shift 2 ;;
    --ckpt_casspr) CKPT_CASSPR="$2"; shift 2 ;;

    --trans_config) TRANS_CONFIG="$2"; shift 2 ;;
    --trans_model_config) TRANS_MODEL_CONFIG="$2"; shift 2 ;;

    --casspr_config) CASSPR_CONFIG="$2"; shift 2 ;;
    --casspr_model_config) CASSPR_MODEL_CONFIG="$2"; shift 2 ;;

    --run_prefix) RUN_PREFIX="$2"; shift 2 ;;
    --skip_eval) SKIP_EVAL=1; shift ;;

    -h|--help) usage; exit 0 ;;
    *) err "Unknown argument: $1"; usage; exit 1 ;;
  esac
done

require_file "$PROTOCOL" "protocol"
require_file "$MANIFEST_DB" "manifest_db"
require_file "$MANIFEST_Q" "manifest_q"
mkdir -p "$DESCRIPTORS_DIR"

normalize_baselines() {
  local raw="$1"
  if [[ "$raw" == "all" ]]; then
    echo "minkloc3d,transloc3d,casspr"
  else
    echo "$raw"
  fi
}

run_extract() {
  local baseline="$1"
  local repo_root="$2"
  local ckpt="$3"
  local extra_args=("${@:4}")

  require_dir "$repo_root" "repo_root for $baseline"
  require_file "$ckpt" "checkpoint for $baseline"

  local db_out="$DESCRIPTORS_DIR/${baseline}_db_desc.npy"
  local q_out="$DESCRIPTORS_DIR/${baseline}_q_desc.npy"

  local cmd_common=(
    python3 scripts/extract_desc.py
    --baseline "$baseline"
    --repo_root "$repo_root"
    --ckpt "$ckpt"
    --device "$DEVICE"
    --batch_size "$BATCH_SIZE"
    --num_points "$NUM_POINTS"
    --quantization_size "$QUANTIZATION_SIZE"
  )

  if [[ "$USE_FP16" -eq 1 ]]; then
    cmd_common+=(--fp16)
  fi
  if [[ "${#extra_args[@]}" -gt 0 ]]; then
    cmd_common+=("${extra_args[@]}")
  fi

  log "Extracting DB descriptors for $baseline"
  "${cmd_common[@]}" --manifest "$MANIFEST_DB" --out "$db_out"

  log "Extracting Q descriptors for $baseline"
  "${cmd_common[@]}" --manifest "$MANIFEST_Q" --out "$q_out"

  echo "$db_out|$q_out"
}

make_protocol_with_desc() {
  local src_protocol="$1"
  local db_desc="$2"
  local q_desc="$3"
  local baseline="$4"
  local out_protocol="$5"

  python3 - "$src_protocol" "$db_desc" "$q_desc" "$baseline" "$out_protocol" <<'PY'
from pathlib import Path
import sys
import yaml

src, db_desc, q_desc, baseline, out = sys.argv[1:6]
with Path(src).open('r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
if not isinstance(cfg, dict):
    raise ValueError('Protocol YAML must parse to dict')
if 'descriptors' not in cfg or not isinstance(cfg['descriptors'], dict):
    cfg['descriptors'] = {}
cfg['descriptors']['db'] = db_desc
cfg['descriptors']['q'] = q_desc
cfg['name'] = f"{cfg.get('name', 'protocol')}_{baseline}"
Path(out).parent.mkdir(parents=True, exist_ok=True)
with Path(out).open('w', encoding='utf-8') as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PY
}

run_eval_for_baseline() {
  local baseline="$1"
  local db_desc="$2"
  local q_desc="$3"

  local tmp_protocol="/tmp/${RUN_PREFIX}_${baseline}_protocol.yaml"
  make_protocol_with_desc "$PROTOCOL" "$db_desc" "$q_desc" "$baseline" "$tmp_protocol"

  local run_name="${RUN_PREFIX}_${baseline}"
  log "Running protocol for $baseline -> runs/${run_name}/metrics.json"
  python3 scripts/run_protocol.py --protocol "$tmp_protocol" --run_name "$run_name"
}

IFS=',' read -r -a BL_ARR <<< "$(normalize_baselines "$BASELINES")"

for baseline in "${BL_ARR[@]}"; do
  case "$baseline" in
    minkloc3d)
      if [[ -z "$CKPT_MINKLOC3D" ]]; then
        err "--ckpt_minkloc3d is required when running minkloc3d"
        exit 1
      fi
      pair=$(run_extract "$baseline" "$REPO_MINKLOC3D" "$CKPT_MINKLOC3D")
      db_desc="${pair%%|*}"
      q_desc="${pair##*|}"
      if [[ "$SKIP_EVAL" -eq 0 ]]; then
        run_eval_for_baseline "$baseline" "$db_desc" "$q_desc"
      fi
      ;;

    transloc3d)
      if [[ -z "$CKPT_TRANSLOC3D" ]]; then
        err "--ckpt_transloc3d is required when running transloc3d"
        exit 1
      fi
      trans_extra=()
      [[ -n "$TRANS_CONFIG" ]] && trans_extra+=(--config "$TRANS_CONFIG")
      [[ -n "$TRANS_MODEL_CONFIG" ]] && trans_extra+=(--model_config "$TRANS_MODEL_CONFIG")

      pair=$(run_extract "$baseline" "$REPO_TRANSLOC3D" "$CKPT_TRANSLOC3D" "${trans_extra[@]}")
      db_desc="${pair%%|*}"
      q_desc="${pair##*|}"
      if [[ "$SKIP_EVAL" -eq 0 ]]; then
        run_eval_for_baseline "$baseline" "$db_desc" "$q_desc"
      fi
      ;;

    casspr)
      if [[ -z "$CKPT_CASSPR" ]]; then
        err "--ckpt_casspr is required when running casspr"
        exit 1
      fi
      casspr_extra=()
      [[ -n "$CASSPR_CONFIG" ]] && casspr_extra+=(--config "$CASSPR_CONFIG")
      [[ -n "$CASSPR_MODEL_CONFIG" ]] && casspr_extra+=(--model_config "$CASSPR_MODEL_CONFIG")

      pair=$(run_extract "$baseline" "$REPO_CASSPR" "$CKPT_CASSPR" "${casspr_extra[@]}")
      db_desc="${pair%%|*}"
      q_desc="${pair##*|}"
      if [[ "$SKIP_EVAL" -eq 0 ]]; then
        run_eval_for_baseline "$baseline" "$db_desc" "$q_desc"
      fi
      ;;

    *)
      err "Unsupported baseline in --baselines: $baseline"
      exit 1
      ;;
  esac
done

log "Done. Descriptor files are under: $DESCRIPTORS_DIR"
if [[ "$SKIP_EVAL" -eq 0 ]]; then
  log "Metrics are under: runs/${RUN_PREFIX}_<baseline>/metrics.json"
fi
