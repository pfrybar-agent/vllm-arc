FROM intel/llm-scaler-vllm:0.31.0-b1-experimental@sha256:a397e04d66494637862b1927ee92ab4dd8b2f03f0dc9d359ec9536959a88e704

LABEL org.opencontainers.image.title="vllm-arc" \
      org.opencontainers.image.description="Intel LLM Scaler with W4A16 compile and Jinja fixes and Muse parsers" \
      org.opencontainers.image.source="https://github.com/pfrybar-agent/vllm-arc"

# Mount only build inputs. Leave the base vllm serve entrypoint intact.
RUN --network=none --mount=type=bind,source=patches,target=/build/patches \
    --mount=type=bind,source=vendor,target=/build/vendor \
    python3 -B /build/patches/install.py

COPY LICENSE NOTICE /usr/share/doc/vllm-arc/
RUN --network=none --mount=type=bind,source=tests,target=/build/tests \
    --mount=type=bind,source=examples,target=/build/examples \
    HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 python3 -B /build/tests/offline.py
RUN --network=none --mount=type=bind,source=tests,target=/build/tests \
    --mount=type=bind,source=examples,target=/build/examples \
    HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 python3 -B /build/tests/qwen.py
