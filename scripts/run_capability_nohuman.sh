#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE="$ROOT_DIR/experiments/01-capability/nohuman-formal-v1.json"
WORKERS=1
MODE=formal
RESUME=0
DRY_RUN=0
OUT_DIR=""
MODEL_SLUGS=""

usage() {
  echo "Usage: bash scripts/run_capability_nohuman.sh [--smoke] [--dry-run] [--resume] [--workers N] [--models SLUG[,SLUG...]] OUT_DIR"
}

while (($#)); do
  case "$1" in
    --smoke) MODE=smoke; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --resume) RESUME=1; shift ;;
    --workers)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      WORKERS="$2"; shift 2 ;;
    --models)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      MODEL_SLUGS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *)
      [[ -z "$OUT_DIR" ]] || { echo "Only one OUT_DIR is allowed" >&2; exit 2; }
      OUT_DIR="$1"; shift ;;
  esac
done

[[ -n "$OUT_DIR" ]] || { usage >&2; exit 2; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "--workers must be a positive integer" >&2; exit 2; }

WORKSPACE_ENV_PYTHON="$(readlink -f "$ROOT_DIR/../../conda_envs/fulfill/bin/python" 2>/dev/null || true)"
if [[ -n "${FULFILL_PYTHON:-}" && -x "${FULFILL_PYTHON}" ]]; then
  PYTHON_CMD=("$FULFILL_PYTHON")
elif [[ "${CONDA_DEFAULT_ENV:-}" == "fulfill" ]]; then
  PYTHON_CMD=(python)
elif [[ -n "$WORKSPACE_ENV_PYTHON" && -x "$WORKSPACE_ENV_PYTHON" ]]; then
  PYTHON_CMD=("$WORKSPACE_ENV_PYTHON")
elif command -v conda >/dev/null 2>&1; then
  PYTHON_CMD=(conda run -n fulfill python)
else
  echo "Activate conda environment 'fulfill' or set FULFILL_PYTHON to its Python executable." >&2
  exit 2
fi

cd "$ROOT_DIR"
if [[ "$DRY_RUN" -eq 0 ]]; then
  for panel in static/data/instances/basic_20; do
    [[ -d "$panel" ]] || {
      echo "Missing frozen panel: $panel" >&2
      echo "Restore the basic_001–020 training instances before starting runs." >&2
      exit 2
    }
  done
fi

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf -- "$TMP_ROOT"' EXIT
PLAN_FILE="$TMP_ROOT/plan.json"
BUILD_ARGS=("$CONFIG_FILE" --out "$PLAN_FILE")
[[ "$MODE" == "smoke" ]] && BUILD_ARGS+=(--smoke)
if [[ -n "$MODEL_SLUGS" ]]; then
  IFS=',' read -r -a SELECTED_MODELS <<< "$MODEL_SLUGS"
  BUILD_ARGS+=(--models "${SELECTED_MODELS[@]}")
fi
"${PYTHON_CMD[@]}" scripts/build_capability_plan.py "${BUILD_ARGS[@]}"

RUN_ARGS=("$PLAN_FILE" --out-dir "$OUT_DIR" --workers "$WORKERS")
[[ "$DRY_RUN" -eq 1 ]] && RUN_ARGS+=(--dry-run)
[[ "$RESUME" -eq 1 ]] && RUN_ARGS+=(--resume)
exec "${PYTHON_CMD[@]}" scripts/run_batch.py "${RUN_ARGS[@]}"
