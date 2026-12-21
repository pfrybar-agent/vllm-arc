#!/usr/bin/env bash
# Run on a disposable GitHub-hosted runner. The unpacked Intel image is ~26 GB.
set -euo pipefail
docker compose -f examples/muse-glimmer-1.5/compose.yaml config --quiet
docker compose -f examples/qwen3.8-27b-int4/compose.yaml config --quiet
if [[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]]; then
    if (( $(df -BG --output=avail /var/lib/docker | tail -1 | tr -dc 0-9) < 40 )); then
        # Reclaim the hosted VM's unused Android, Haskell and .NET SDK space.
        sudo rm -rf /usr/local/lib/android /usr/local/.ghcup /usr/share/dotnet
    fi
    df -h /
fi
docker build --progress=plain --provenance=false \
    --label "org.opencontainers.image.revision=${GITHUB_SHA:-local}" \
    --label "org.opencontainers.image.version=${GITHUB_REF_NAME:-local}" \
    --tag vllm-arc:ci .
docker image inspect vllm-arc:ci --format '{{json .Config.Entrypoint}}' | grep -Fx '["vllm","serve"]'
docker run --network none --rm --entrypoint python3 vllm-arc:ci -B -c \
    'from vllm._version import __version__; print(__version__); assert __version__ == "0.31.0+xpu.llmscaler"'
