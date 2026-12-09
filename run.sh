#!/usr/bin/env bash
# One command for the whole evaluation:
#   ./run.sh --csv /path/task.csv --images /path/to/images --weights /path/to/weights --out /path/to/output
# Optional: --mode lp|ft|both (default both)   --gpu 0 (default 0)   --models a,b   --task-name name
#           --seed N   --workers N   --ft-epochs N   --cv N   --batch-size N   --skip-check   --skip-download
#           --engine docker|apptainer (default: Docker if it can be used, otherwise Apptainer)
# It pulls the image (or builds it) if needed, downloads missing public weights, checks the installation, then runs.
set -euo pipefail
IMAGE=harrysuzc/harvard-eye-eval:1.0.4      # on Docker Hub; built locally from the Dockerfile if it cannot be pulled
MODE=both; GPU=0; MODELS=all; CHECK=1; DOWNLOAD=1; CSV=; IMAGES=; WEIGHTS=; OUT=; ENGINE=auto
EXTRA=()
need_arg() { [ $# -ge 2 ] || { echo "missing value for $1"; sed -n 2,7p "$0"; exit 1; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --csv) need_arg "$@"; CSV=$2; shift 2;;
    --images) need_arg "$@"; IMAGES=$2; shift 2;;
    --weights) need_arg "$@"; WEIGHTS=$2; shift 2;;
    --out) need_arg "$@"; OUT=$2; shift 2;;
    --mode) need_arg "$@"; MODE=$2; shift 2;;
    --gpu) need_arg "$@"; GPU=$2; shift 2;;
    --models) need_arg "$@"; MODELS=$2; shift 2;;
    --engine) need_arg "$@"; ENGINE=$2; shift 2;;
    --task-name|--seed|--workers|--ft-epochs|--cv|--batch-size) need_arg "$@"; EXTRA+=("$1" "$2"); shift 2;;
    --skip-check) CHECK=0; shift;;
    --skip-download) DOWNLOAD=0; shift;;
    *) echo "unknown option: $1"; sed -n 2,7p "$0"; exit 1;;
  esac
done
if [ -z "$CSV" ] || [ -z "$IMAGES" ] || [ -z "$WEIGHTS" ] || [ -z "$OUT" ]; then sed -n 2,7p "$0"; exit 1; fi
[ -f "$CSV" ] || { echo "CSV not found: $CSV"; exit 1; }
[ -d "$IMAGES" ] || { echo "image folder not found: $IMAGES"; exit 1; }
mkdir -p "$WEIGHTS" "$OUT"
CSV=$(realpath "$CSV"); IMAGES=$(realpath "$IMAGES"); WEIGHTS=$(realpath "$WEIGHTS"); OUT=$(realpath "$OUT")
HERE=$(cd "$(dirname "$0")" && pwd)

docker_ok() { command -v docker >/dev/null && docker info >/dev/null 2>&1; }
apptainer_cmd() { command -v apptainer 2>/dev/null || command -v singularity 2>/dev/null; }
case "$ENGINE" in
  auto)
    if docker_ok; then ENGINE=docker
    elif [ -n "$(apptainer_cmd)" ]; then ENGINE=apptainer; echo "Docker cannot be used here; using Apptainer"
    else echo "neither Docker (usable by this user) nor Apptainer was found; see 'Requirements' in README.md"; exit 1; fi;;
  docker) docker_ok || { echo "cannot use Docker (not installed, or your user is not in the 'docker' group)"; exit 1; };;
  apptainer) [ -n "$(apptainer_cmd)" ] || { echo "apptainer is not installed"; exit 1; };;
  *) echo "unknown engine: $ENGINE (docker or apptainer)"; exit 1;;
esac

if [ $ENGINE = docker ]; then
  if ! docker image inspect $IMAGE >/dev/null 2>&1; then
    echo "== getting the Docker image =="
    docker pull $IMAGE || docker build -t $IMAGE "$HERE"
  fi
else
  APPT=$(apptainer_cmd)
  SIF=${HEE_SIF:-$HERE/harvard-eye-eval_${IMAGE##*:}.sif}     # the Docker image converted to one file (about 4 GB)
  if [ ! -f "$SIF" ]; then
    echo "== getting the image (Docker Hub -> $SIF) =="
    "$APPT" pull "$SIF" docker://$IMAGE
  fi
fi

# run_container GPU|- MOUNTS... -- COMMAND...   (GPU "-" = no GPU and network allowed, used for the download step only)
run_container() {
  local gpu=$1; shift; local mounts=()
  while [ "$1" != "--" ]; do mounts+=("$1"); shift; done; shift
  if [ $ENGINE = docker ]; then
    local opts=(--rm --user "$(id -u):$(id -g)")
    [ "$gpu" = "-" ] || opts+=(--gpus "device=$gpu" --network none --shm-size 8g)
    for m in ${mounts[@]+"${mounts[@]}"}; do opts+=(-v "$m"); done
    docker run "${opts[@]}" -e HF_TOKEN $IMAGE "$@"
  else
    local opts=(--cleanenv --pwd /opt/harvard-eye-eval)
    [ "$gpu" = "-" ] || opts+=(--nv --env "CUDA_VISIBLE_DEVICES=$gpu")
    for m in ${mounts[@]+"${mounts[@]}"}; do opts+=(-B "$m"); done
    APPTAINERENV_HF_TOKEN="${HF_TOKEN:-}" "$APPT" exec "${opts[@]}" "$SIF" python "$@"
  fi
}

want_model() {
  if [ "$MODELS" = "all" ]; then [ "$1" != "retfound-dinov2-meh" ]; return; fi   # not part of the default set
  local clean=${MODELS// /}
  case ",$clean," in *,"$1",*) return 0;; *) return 1;; esac
}

need=0; gated=0
if [ $DOWNLOAD = 1 ]; then
  for pair in \
    harvard-eye-fm-clip:harvard-eye-fm-clip.pth \
    harvard-eye-fm-dinov3:harvard-eye-fm-dinov3.pth \
    retfound-dinov3:retfound_dinov3.pth \
    retfound-mae-cfp:RETFound_mae_natureCFP.pth \
    eva02-clip-orig:eva02_large_patch14_clip_336.merged2b.pth \
    dinov3-orig:dinov3_vitl16_lvd1689m.pth \
    retfound-dinov2-meh:RETFound_dinov2_meh.pth; do
    m=${pair%%:*}; f=${pair#*:}
    if want_model "$m" && [ ! -f "$WEIGHTS/$f" ]; then
      need=1
      case "$m" in retfound-*|dinov3-orig) gated=1;; esac
    fi
  done
fi
if [ $need = 1 ]; then
  echo "== downloading the weights =="
  TOKEN="${HF_TOKEN:-}"
  if [ -z "$TOKEN" ] && [ -f "${HOME:-}/.cache/huggingface/token" ]; then
    TOKEN=$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")
  fi
  if [ -z "$TOKEN" ] && [ $gated = 1 ] && [ -t 0 ]; then
    echo "RETFound and DINOv3 need your Hugging Face token. If you have not yet:"
    echo "  1. log in at https://huggingface.co and click 'Agree and access repository' on"
    echo "       https://huggingface.co/YukunZhou/RETFound_mae_natureCFP"
    echo "       https://huggingface.co/YukunZhou/retfound_dinov3"
    echo "       https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m"
    echo "  2. create a Read token at https://huggingface.co/settings/tokens"
    read -r -s -p "Paste the token (hidden; press Enter to skip these models): " TOKEN; echo
  fi
  # the token is passed through the environment, so that it does not appear on the command line
  HF_TOKEN="$TOKEN" run_container - "$WEIGHTS":/weights -- download_weights.py --weights /weights --models "$MODELS" \
    || echo "WARNING: some weights could not be downloaded; those models will be skipped (see README, 'Weights')"
fi

if [ $CHECK = 1 ]; then
  echo "== checking the installation =="
  HF_TOKEN= run_container "$GPU" -- -m hee_eval.selftest
fi

echo "== running the evaluation =="
HF_TOKEN= run_container "$GPU" "$IMAGES":/data:ro "$CSV":/task.csv:ro "$WEIGHTS":/weights:ro "$OUT":/out -- \
  -m hee_eval.run --csv /task.csv --image-root /data --weights /weights --out /out --mode "$MODE" --models "$MODELS" ${EXTRA[@]+"${EXTRA[@]}"}
echo "Finished. Please send back $(ls -t "$OUT"/harvard_eye_fm_results_*.zip 2>/dev/null | head -1)"
