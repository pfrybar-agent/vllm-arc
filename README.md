# vllm-arc

[![Docker](https://github.com/pfrybar-agent/vllm-arc/actions/workflows/docker.yml/badge.svg)](https://github.com/pfrybar-agent/vllm-arc/actions/workflows/docker.yml)

An independent Docker build of [Intel LLM Scaler](https://github.com/intel/llm-scaler/tree/main/vllm) for Intel Arc GPUs. It keeps Intel's online `sym_int4` weight quantization, guards the W4A16 log call during graph compilation, fixes a Jinja template inspection failure and adds the upstream `muse` reasoning and tool parsers.

The image inherits the base `vllm serve` entrypoint. Choose the model, quantization, cache settings and parsers at launch. No weights, model-specific settings or API credentials are baked in.

**Muse Glimmer 1.5 on a B65** — [Recommendations](docs/muse-glimmer-1.5/README.md) · [Benchmark summary](docs/muse-glimmer-1.5/benchmarks.md) · [Compose and live tests](examples/muse-glimmer-1.5/README.md)

**Qwen3.8 27B** — [Red Hat INT4 with tool calling, reasoning and prefix caching](examples/qwen3.8-27b-int4/README.md)

## Build

On Linux x86-64 with Docker and BuildKit, allow about 40 GB of free space for the Intel base and build cache. No GPU or model is required to build. The build verifies source hashes, applies [two patches](patches/) and runs the [offline tests](tests/offline.py) with networking disabled.

```bash
git clone https://github.com/pfrybar-agent/vllm-arc.git
cd vllm-arc
docker build --progress=plain -t vllm-arc:local .
```

For a [published version](https://github.com/pfrybar-agent/vllm-arc/pkgs/container/vllm-arc), pull its tag and use that image instead. Confirm package visibility before relying on anonymous pulls.

```bash
docker pull ghcr.io/pfrybar-agent/vllm-arc:0.1.0
```

## Serve a local model

Use a host with a working Intel GPU driver and a model supported by the pinned Intel build. The example below publishes Chat Completions on localhost for a trusted host. Set a private bearer key in the shell first. The [Compose example](examples/muse-glimmer-1.5/) uses a mounted secret and extends authentication to health and metrics routes.

```bash
export MODEL_DIR=/absolute/path/to/a/self-contained-model
: "${VLLM_API_KEY:?Set VLLM_API_KEY in your environment first}"
docker run --rm --init -p 127.0.0.1:8000:8000 --device /dev/dri \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --cap-drop ALL --security-opt no-new-privileges --shm-size 12g \
  -e VLLM_API_KEY -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  vllm-arc:local /model --host 0.0.0.0 --dtype float16 --quantization sym_int4
```

Adjust the render device group for your host. The model directory must include its tokenizer and any files referenced by symlinks. For an already quantized model, use the arguments its supported loader expects. To invoke another vLLM subcommand, pass `--entrypoint vllm` before the image name and the subcommand after it.

## Compatibility

The build pins `intel/llm-scaler-vllm:0.31.0-b1-experimental` by digest. The [Intel documentation](https://github.com/intel/llm-scaler/blob/main/vllm/README.md) describes the prebuilt base as a demo image. Treat this derivative as experimental. Test inference on your own hardware before deploying. The offline checks cover parser behavior, API serialization, CLI compatibility and the example's access controls. They cannot establish XPU performance, kernel correctness or model quality.

- Intel's runtime INT4 path operates on the original weights. The custom Meta QAD loader is outside this project.
- The `muse` pair is opt-in. Existing `muse_glimmer` and other parser registrations remain available.
- [Patch notes and provenance](patches/README.md) explain the upstream source version, local adjustments and upgrade checks.

## Releases

The [workflow](.github/workflows/docker.yml) builds and tests pull requests, pushes to main and manual runs. A push of a stable tag such as `v0.1.0` rebuilds, runs the same tests and publishes `0.1.0` and `latest` to GHCR using the workflow's package permission. Use version tags or digests for repeatable deployments. The most recently published stable tag updates `latest`.

Project sources are licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Base image components and model files carry their own terms.
