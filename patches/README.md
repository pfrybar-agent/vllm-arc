# Patches and source provenance

The [Dockerfile](../Dockerfile) pins the Intel image by digest. [install.py](install.py) verifies the expected SHA-256 hashes of the four original Python modules and three upstream files. It installs the new modules in the image, applies the diffs with zero fuzz and compiles the affected Python sources. A changed input or module collision fails the build.

## Changes

- [intel.patch](intel.patch) avoids tracing the one-time W4A16 log call in `torch.compile`. The kernel invocation is unchanged. For Jinja content-format detection, assigning a message list to a namespace attribute no longer triggers a name assertion.
- [muse.patch](muse.patch) adds `muse` to the reasoning and tool registries and uses the tool ID helper's 0.31 import path. It leaves `muse_glimmer` intact. This backports the Python parsers, without replacing the rest of vLLM's parser engine.

## Upstream files

The [unmodified copies](../vendor/vllm/) below are from vLLM v0.35.0 under [Apache 2.0](../LICENSE). The loader copies them into their package directories before patching. All files are attributed to the contributors to the vLLM project.

| File | Git blob ID |
|---|---|
| [muse_tool_parser.py](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/tool_parsers/muse_tool_parser.py) | `4fe985a1d184040d714e310f35ef4756cba466eb` |
| [muse_reasoning_parser.py](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/reasoning/muse_reasoning_parser.py) | `e2953e824e52bf4933c8d8b52a795554e2e91f04` |
| [schema_types.py](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/tool_parsers/schema_types.py) | `3f40ce0098cbceedb876004b01a07e888ad19e6d` |

## Updating

Review Intel's quantization registry before moving to another base. Upstream vLLM XPU 0.35 does not expose Intel LLM Scaler's `sym_int4` option. If either parser is native in a new base, review whether the backport can be removed. Compare each diff with the new source and update the pins only after that review.

The default build uses a tiny character tokenizer with synthetic turns. For an additional check with a real Glimmer tokenizer, set `TOKENIZER_DIR` to a self-contained directory with local tokenizer files, the chat template and generation metadata. Run this from the repository root.

```bash
docker run --rm --network none --cap-drop ALL --entrypoint python3 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -v "$PWD/tests:/build/tests:ro" \
  -v "$PWD/examples/muse-glimmer-1.5/compose.yaml:/build/examples/muse-glimmer-1.5/compose.yaml:ro" \
  -v "$PWD/examples/common/guard.py:/build/examples/common/guard.py:ro" \
  -v "$PWD/examples/muse-glimmer-1.5/smoke.py:/build/examples/muse-glimmer-1.5/smoke.py:ro" \
  -v "$TOKENIZER_DIR:/metadata:ro" \
  vllm-arc:local -B /build/tests/offline.py --tokenizer /metadata
```

Repeat the GPU acceptance checks in the [example](../examples/muse-glimmer-1.5/README.md) after changing the base, parser code, prompt template or quantization.

## Qwen compatibility

The build checks the [Qwen example](../examples/qwen3.8-27b-int4/) against the image's CLI and parser registry. For template, compressed-tensors detection and streamed tool checks, set `TOKENIZER_DIR` to an unpacked copy of the pinned Red Hat configuration, tokenizer and chat template. The test runs offline without model weights or GPU access.

```bash
docker run --rm --network none --cap-drop ALL --entrypoint python3 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -v "$PWD/tests:/build/tests:ro" \
  -v "$PWD/examples/qwen3.8-27b-int4/compose.yaml:/build/examples/qwen3.8-27b-int4/compose.yaml:ro" \
  -v "$TOKENIZER_DIR:/metadata:ro" \
  ghcr.io/pfrybar-agent/vllm-arc:0.1.0 -B /build/tests/qwen.py --metadata /metadata
```
