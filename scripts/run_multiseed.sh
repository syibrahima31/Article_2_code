#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE_CONFIG_ARG="${1:-configs/mitdb_article.yaml}"
SEEDS_CSV="${2:-42,43,44,45,46}"
GEN_CONFIG_DIR_REL="${3:-configs/generated/multiseed}"
OUTPUT_PREFIX_REL="${4:-outputs/mitdb_article_seed}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

if [[ "${BASE_CONFIG_ARG}" = /* ]]; then
  BASE_CONFIG_PATH="${BASE_CONFIG_ARG}"
else
  BASE_CONFIG_PATH="${ROOT_DIR}/${BASE_CONFIG_ARG}"
fi

if [[ ! -f "${BASE_CONFIG_PATH}" ]]; then
  echo "Base config not found: ${BASE_CONFIG_PATH}" >&2
  exit 1
fi

GEN_CONFIG_DIR_PATH="${ROOT_DIR}/${GEN_CONFIG_DIR_REL}"
mkdir -p "${GEN_CONFIG_DIR_PATH}"

IFS=',' read -r -a SEEDS <<< "${SEEDS_CSV}"

for raw_seed in "${SEEDS[@]}"; do
  seed="$(echo "${raw_seed}" | xargs)"
  if [[ -z "${seed}" ]]; then
    continue
  fi
  if ! [[ "${seed}" =~ ^[0-9]+$ ]]; then
    echo "Invalid seed '${seed}'. Use comma-separated integers." >&2
    exit 1
  fi

  generated_config_rel="${GEN_CONFIG_DIR_REL}/$(basename "${BASE_CONFIG_PATH%.yaml}")_seed${seed}.yaml"
  generated_config_path="${ROOT_DIR}/${generated_config_rel}"
  output_dir_rel="${OUTPUT_PREFIX_REL}${seed}"

  "${PYTHON_BIN}" - "${BASE_CONFIG_PATH}" "${generated_config_path}" "${seed}" "${output_dir_rel}" <<'PY'
import sys
from pathlib import Path

import yaml

base_config, output_config, seed, output_dir = sys.argv[1:]

with open(base_config, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg["seed"] = int(seed)
cfg.setdefault("experiments", {})
cfg["experiments"]["output_dir"] = output_dir
cfg["experiments"]["checkpoint_dir"] = f"{output_dir}/checkpoints"

Path(output_config).parent.mkdir(parents=True, exist_ok=True)
with open(output_config, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PY

  echo "[multiseed] seed=${seed} config=${generated_config_rel}"
  (cd "${ROOT_DIR}" && "${PYTHON_BIN}" -m src.main --config "${generated_config_rel}")
done

echo "[multiseed] completed."
