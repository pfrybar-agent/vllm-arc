# Run the Glimmer example

This is an optional, text-only Chat Completions service for a trusted Linux host. Read the [B65 recommendations](../../docs/muse-glimmer-1.5/) and [benchmark summary](../../docs/muse-glimmer-1.5/benchmarks.md).

## Before starting

Use Docker Compose v2 or later, Python 3.10+ and a working Intel GPU driver with `/dev/dri`. Run as a non-root Docker user. Keep the B65 free during startup.

Prepare local files for both [Meta's BF16 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and the [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) under the applicable model terms. The container runs with Hugging Face offline mode and mounts both paths read-only.

| Variable | Default path |
|---|---|
| `GLIMMER_REPO` | `~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B` |
| `GLIMMER_DRAFT` | `~/models/Muse-Glimmer-1.5-30B-assistant` |

The target path is the cache repository containing both `blobs/` and `snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/`. The assistant directory must contain its own config and weights. If you use another snapshot, change the first command argument in `compose.yaml` and recheck the tokenizer and template.

## Start and verify

From the repository root, build locally and prepare the example.

```bash
docker build -t vllm-arc:local .
cd examples/muse-glimmer-1.5
python3 setup.py
```

The setup script creates `.env`, a private `secrets/api.key` and a cache directory. It preserves existing settings and keys. Check the detected device groups in `.env`, especially on hosts with multiple GPUs. Use absolute paths for local overrides. To use a published image, set `ARC_IMAGE` to its GHCR reference in `.env` and skip the local build.

```bash
docker compose config --quiet
docker compose up -d --wait --wait-timeout 1500
python3 smoke.py
```

Compilation can take several minutes. To follow startup in another terminal, use `docker compose logs -f glimmer` from this directory. Docker health checks require both the engine and model endpoint to respond. After the tests pass, you can set `ARC_RESTART=unless-stopped` in `.env` and run `docker compose up -d --wait --wait-timeout 1500` again. This recreates the container. Docker does not automatically restart a process solely because it is unhealthy.

The basic test checks anonymous access rejection, effective reasoning effort, a sampled reply, streaming, tool choice, typed arguments, a simulated tool-result round trip and two distinct cached branches. Exact checks request temperature zero. The optional tests use actual inference time and can be run together.

```bash
python3 smoke.py --extended --mixed
```

- `--extended` adds concurrent replies, a tool round trip at the server defaults and three JSON value checks.
- `--mixed` compares cached 8K clients alone and alongside a new 32K request submitted earlier, together or later. The script reports observed cache hits and both generated and visible response times.

A test failure leaves the service running for inspection. Use `docker compose down` to stop and remove this example's container. Your local models, compilation cache and key are retained.

## Connect a client

Use model `glimmer`. From this directory on the server, set the following variables for an OpenAI-compatible client.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY="$(cat secrets/api.key)"
```

If you change `ARC_PORT`, update the client URL. The example publishes on IPv4 loopback and requires a bearer key even for metrics, tokenization and health routes. Use SSH port forwarding for a remote client and transfer the credential securely. Protect access to Docker and the key file. Keep the server off the public internet. There is no TLS termination, rate limiting or per-user isolation. See [vLLM security guidance](https://docs.vllm.ai/en/latest/usage/security/) and [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/).
