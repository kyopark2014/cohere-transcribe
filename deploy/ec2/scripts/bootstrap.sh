#!/bin/bash
# Docker + NVIDIA Container Toolkit 을 준비하고 Cohere Transcribe 2 를 vLLM 으로 기동한다.
# 설정: /etc/cohere-asr.env (CDK user-data 가 이 스크립트보다 먼저 작성).
# 주의: API 키/토큰이 로그에 남지 않도록 set -x 를 쓰지 않는다.
set -euo pipefail

# shellcheck disable=SC1091
source /etc/cohere-asr.env

LOG=/var/log/cohere-asr-bootstrap.log
exec > >(tee -a "${LOG}") 2>&1

echo "=== cohere-transcribe EC2 bootstrap $(date -Is) ==="
echo "MODEL_ID=${MODEL_ID}"
echo "VLLM_IMAGE=${VLLM_IMAGE}"
echo "PORT=${PORT}"

dnf -y update || true
# AL2023 은 curl-minimal 을 쓰므로 curl 설치와 충돌한다.
dnf -y install docker jq curl-minimal || dnf -y install docker jq || yum -y install docker jq
command -v curl >/dev/null 2>&1 || dnf -y install curl-minimal || true

systemctl enable --now docker

if ! command -v nvidia-ctk >/dev/null 2>&1; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo \
    | tee /etc/yum.repos.d/nvidia-container-toolkit.repo >/dev/null
  dnf -y install nvidia-container-toolkit || yum -y install nvidia-container-toolkit
fi
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

mkdir -p /opt/cohere-asr/hf-cache
chmod 777 /opt/cohere-asr/hf-cache

EXTRA_ARGS=()
if [[ -n "${SERVE_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${SERVE_ARGS})
fi

# 비밀 값은 명령줄(ps 에 노출) 대신 env 로 전달한다. 빈 값이면 아예 넘기지 않는다.
SECRET_ENV=()
[[ -n "${VLLM_API_KEY:-}" ]] && SECRET_ENV+=(-e "VLLM_API_KEY=${VLLM_API_KEY}")
[[ -n "${HF_TOKEN:-}" ]] && SECRET_ENV+=(-e "HF_TOKEN=${HF_TOKEN}")

docker pull "${VLLM_IMAGE}"
docker rm -f cohere-asr >/dev/null 2>&1 || true

# 모델 카드의 H100 튜닝 플래그(max-num-seqs 1024, CUDA graph 1024 등)는 L4 24GB 에 과하므로
# 동시성만 낮추고 나머지는 vLLM 기본값을 쓴다.
docker run -d --name cohere-asr --restart unless-stopped \
  --gpus all --ipc host \
  -p "${PORT}:8000" \
  -v /opt/cohere-asr/hf-cache:/root/.cache/huggingface \
  -e PYTHONUNBUFFERED=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=2 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 \
  -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 \
  -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
  "${SECRET_ENV[@]}" \
  "${VLLM_IMAGE}" \
  "${MODEL_ID}" \
  --served-model-name cohere \
  --trust-remote-code \
  --host 0.0.0.0 --port 8000 \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  "${EXTRA_ARGS[@]}"

echo "=== bootstrap 완료; vLLM 로딩은 백그라운드에서 계속됩니다 (docker logs -f cohere-asr) ==="
