#!/usr/bin/env bash
# This folder is one training run. It needs bash and uv (https://docs.astral.sh/uv/), not Loopomi.
#
#   bash run.sh                  train, then answer the practice questions
#   bash run.sh train            train only
#   bash run.sh answer practice  answer questions/practice.jsonl with the trained model
#   bash run.sh answer test      the same for questions/test.jsonl, once it has been released
#   (add --base to answer with the model as it was before training)
#
# The base model must be in the Hugging Face cache. To let it be downloaded: HF_HUB_OFFLINE=0 bash run.sh
set -u -o pipefail
cd "$(dirname "$0")" || exit 1

ENV="${BLUEFOLD_ENV:-$PWD/env}"
if [ -z "${BLUEFOLD_ENV:-}" ] && [ ! -f "$ENV/.ready" ]; then
  command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
  uv venv --clear --python 3.12 "$ENV" && uv pip install --require-hashes --python "$ENV/bin/python" -r requirements.lock && touch "$ENV/.ready" || exit 1
fi

# Some tools start a second program of their environment by its name, as Axolotl does with accelerate:
# https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/src/axolotl/cli/utils/train.py (_launch_accelerate_training)
export PATH="$ENV/bin:$PATH"
# Files the tool needs stay in out/. Settings saved elsewhere on this computer cannot change the run.
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
export HF_HOME="$PWD/out/hf-home" HF_DATASETS_CACHE="$PWD/out/cache" TRACKIO_DIR="$PWD/out/trackio"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${HF_HUB_OFFLINE:-1}" HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 AXOLOTL_DO_NOT_TRACK=1 GRADIO_ANALYTICS_ENABLED=False
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
# Trackio stays on this computer.
unset TRACKIO_SPACE_ID TRACKIO_SERVER_URL TRACKIO_BUCKET_ID TRACKIO_WEBHOOK_URL TRACKIO_WRITE_TOKEN TRACKIO_DATASET_ID

train() {
  if [ -e out/started ]; then echo "This folder already holds a run. Use a fresh copy."; exit 1; fi
  mkdir -p out answers
  date +%s > out/started
  # These two lines show where the training begins and ends in log.txt. Answers can come before and after it.
  printf '\nThe training starts.\n'
  # The check makes sure training and answering show the model the same text.
  "$ENV/bin/python" answer.py --check &&
  @TRAIN@
  code=$?
  # MLX-LM leaves no chat template beside the trained model. Other programs need this one to show it the same text.
  if [ "$code" = 0 ]; then cp chat_template.jinja out/chat_template.jinja; fi
  printf '{"started": %s, "ended": %s, "exitCode": %s}\n' "$(cat out/started)" "$(date +%s)" "$code" > out/exit.json
  printf '\nThe training ended with exit code %s.\n' "$code"
  return $code
}

case "${1:-all}" in
  train) train 2>&1 | tee -a log.txt ;;
  answer) shift; "$ENV/bin/python" answer.py "$@" 2>&1 | tee -a log.txt ;;
  all) { train && "$ENV/bin/python" answer.py practice; } 2>&1 | tee -a log.txt ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
