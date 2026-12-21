# Qwen3.8 27B on Intel Arc

Serve [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) as `qwen3.8-27b` with the [published vllm-arc image](https://github.com/pfrybar-agent/vllm-arc/pkgs/container/vllm-arc). The [Compose file](compose.yaml) pins image `0.1.0` and [model revision 23af095](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4/tree/23af0959d2c3a48290e57392f450dfcdce98246f). It uses the same image as Muse Glimmer.

## Start

Use a trusted Linux x86-64 host with a working Intel GPU driver, `/dev/dri`, Docker Compose v2 or later and Python 3.10+. Run as a non-root Docker user. Stop any other service using the same GPU or port first.

From the repository root, run the following commands.

```bash
cd examples/qwen3.8-27b-int4
python3 setup.py
docker compose config --quiet
docker compose up -d --wait --wait-timeout 2400
python3 smoke.py
```

Setup writes the local user and GPU groups to `.env`, creates a private `secrets/api.key` and prepares the cache directories. It preserves existing settings and keys. Check the group IDs on multi-GPU hosts. You can set `ARC_IMAGE=vllm-arc:local` in `.env` for a local build.

The first launch can download weights and compile kernels. Follow it in another terminal with `docker compose logs -f qwen`. The container uses the existing `~/.cache/huggingface/hub` directory. The Hugging Face login token in the parent directory stays on the host. Ensure your user can write the cached model and lock directories, especially after running a previous container as root. Once the pinned snapshot is cached, set `HF_HUB_OFFLINE=1` in `.env` to use it offline. Compilation artifacts go in `~/.cache/vllm/arc-qwen38` to avoid mixing builds.

The smoke test checks authentication, the served model name, automatic tool selection and arguments, then sends a simulated tool result and checks the final answer. It uses temperature zero and never executes a generated tool call. Run `docker compose down` to remove the container and retain the key and caches.

## Settings

| Setting | Value |
|---|---|
| Model name for clients | `qwen3.8-27b` |
| Maximum input plus output | 200,000 tokens per sequence |
| Active sequences | Up to 4, sharing GPU memory |
| GPU memory utilization | 0.95 |
| Prefix caching and prompt token details | Enabled |
| Automatic tool choice | `qwen3_coder` |
| Reasoning | `qwen3` parser, medium effort, `preserve_thinking=true` |
| Sampling defaults | Temperature 1.0, top-p 0.95, top-k 20 |

The [checkpoint configuration](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4/blob/main/config.json) specifies compressed-tensors INT4 with 128-weight groups. Leave `--quantization` and `--dtype` on automatic detection. The image recognizes the architecture without `--trust-remote-code`. Intel's online `sym_int4` and the Glimmer draft model do not apply here.

The [chat template](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4/blob/main/chat_template.jinja) uses prior assistant reasoning when the client sends it back as `reasoning_content`. This can increase prompt length. The server uses the checkpoint's [generation defaults](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4/blob/main/generation_config.json) unless a request overrides them.

**Capacity depends on the GPU.** Four active sequences share a single KV cache budget. Setting the length to 200,000 does not reserve four full contexts. If startup reports insufficient KV capacity, reduce `--max-model-len` in `compose.yaml` to `131072` or `65536` and rerun the start and smoke commands. If profiling runs out of memory, also try `--max-num-seqs 1`. The offline checks validate configuration and parser behavior. Live kernel support, memory use and throughput still need an XPU run.

## Client access

The service binds to IPv4 loopback and requires a bearer key on all HTTP routes, including metrics and health. It uses non-root access to `/dev/dri` and 12 GiB of private shared memory. It runs without privileged mode or host IPC.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY="$(cat secrets/api.key)"
```

Use `qwen3.8-27b` as the model. Update the URL if you set `ARC_PORT`. For remote clients, use an SSH tunnel and transfer the key securely. Keep the service off the public internet. See [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/) and [vLLM security guidance](https://docs.vllm.ai/en/v0.31.0/usage/security/).
