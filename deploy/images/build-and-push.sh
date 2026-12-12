#!/usr/bin/env bash
# Build the Reality Engine release images used by the Helm charts and push them to AWS ECR.
#
#   deploy/images/build-and-push.sh [--no-push] [component ...]
#   components: viewer trellis rendering ollama blueprints-api mongo   (default: all)
#
# Tags: ${ECR_REPO}:<component>-${VERSION}  (e.g. reality-engine:viewer-1.0.0), linux/arm64 (DGX Spark / GB10).
# Release images are thin layers on the images running in the docker-compose stack (see each Dockerfile),
# built with the local "default" builder (it sees local base images) and --no-cache.
# Requires: docker, aws CLI with ECR push rights. Every step is printed; output is also logged to
# deploy/images/build-<timestamp>.log.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION="${VERSION:-1.0.0}"
AWS_REGION="${AWS_REGION:-us-east-1}"
AWS_ACCOUNT="${AWS_ACCOUNT:-172176423313}"
REGISTRY="${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com"
ECR_REPO="${ECR_REPO:-${REGISTRY}/reality-engine}"
BLUEPRINTS_DIR="${BLUEPRINTS_DIR:-$HOME/splat-blueprints}"
PUSH=1
COMPONENTS=()
for arg in "$@"; do
  case "$arg" in
    --no-push) PUSH=0 ;;
    *) COMPONENTS+=("$arg") ;;
  esac
done
[ ${#COMPONENTS[@]} -eq 0 ] && COMPONENTS=(viewer trellis rendering ollama blueprints-api mongo)

LOG="${REPO_ROOT}/deploy/images/build-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
step() { echo "$(date +%T) ▶ $*"; }
cd "$REPO_ROOT"

build() {  # build <component> <dockerfile> <context args...>
  local name="$1" dockerfile="$2"; shift 2
  step "build ${ECR_REPO}:${name}-${VERSION}"
  docker buildx build --builder default --no-cache --platform linux/arm64 --progress plain \
    -f "$dockerfile" "$@" -t "${ECR_REPO}:${name}-${VERSION}" deploy/images
}

for c in "${COMPONENTS[@]}"; do
  case "$c" in
    viewer) build viewer deploy/images/viewer.Dockerfile \
              --build-context viewer=supersplat-viewer --build-context common=shared/viewer_common ;;
    trellis) build trellis deploy/images/trellis.Dockerfile \
              --build-context trellis=trellis-service --build-context hfcache=trellis-data/hf-cache ;;
    rendering) build rendering deploy/images/rendering.Dockerfile --build-context rendering=rendering-service ;;
    ollama) build ollama deploy/images/ollama.Dockerfile --build-context ollama=ollama-data/models ;;
    blueprints-api)
      step "build ${ECR_REPO}:blueprints-api-${VERSION} from ${BLUEPRINTS_DIR}/backend ($(git -C "$BLUEPRINTS_DIR" log -1 --format='%h %cs'))"
      docker buildx build --builder default --no-cache --platform linux/arm64 --progress plain \
        -t "${ECR_REPO}:blueprints-api-${VERSION}" "${BLUEPRINTS_DIR}/backend" ;;
    mongo)
      step "mirror mongo:7.0.15 -> ${ECR_REPO}:mongo-7.0.15"
      docker image inspect mongo:7.0.15 >/dev/null 2>&1 || docker pull --platform linux/arm64 mongo:7.0.15
      docker tag mongo:7.0.15 "${ECR_REPO}:mongo-7.0.15" ;;
    *) echo "unknown component: $c" >&2; exit 2 ;;
  esac
done

[ "$PUSH" -eq 1 ] || { step "built (no push)"; exit 0; }

step "ECR login ${REGISTRY}"
aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$REGISTRY"
for c in "${COMPONENTS[@]}"; do
  tag="${c}-${VERSION}"; [ "$c" = mongo ] && tag="mongo-7.0.15"
  step "push ${ECR_REPO}:${tag}"
  docker push "${ECR_REPO}:${tag}"
done
step "done; log: $LOG"
