# Muse Glimmer 1.5 on one Intel Arc Pro B65

Start with the BF16 target, Intel runtime INT4 for the target and DFlash2 assistant, and FP16 computation. This is the H7 configuration in the [benchmark summary](benchmarks.md). The [Compose example](../../examples/muse-glimmer-1.5/) includes an authenticated endpoint and live tests.

The benchmark hardware was a single 32 GB Arc Pro B65 with about 30.3 GiB available to the runtime. These settings assume the GPU is dedicated to inference. Run the live tests on your own GPU before serving clients.

## Recommended settings

| Option | Starting value | Why |
|---|---|---|
| Target and draft quantization | `sym_int4` | Uses Intel's online quantization. No separate weight conversion. |
| Compute and KV cache | `float16` / `auto` | Retains the tested default cache precision. FP8 KV helped capacity and cost time on some workloads. |
| Maximum model length | 131072 | Includes the prompt, reasoning and answer. Five active sequences share available KV memory. |
| Concurrent sequences | 5 | A useful ceiling for a few agents. Five full 128K prompts would exceed the observed cache pool. |
| Batched tokens | 1024 | Balances throughput and the delay between streamed chunks during a long prefill. |
| Prefix cache | Enabled, retention interval 2048 | Reuses sliding-window state across branches and mid-prompt edits. Keep stable material at the start. |
| Long prefill threshold | 0 | Measured baseline. Trial 256 if cached clients wait too long during a large prefill. |
| GPU memory utilization / block size | 0.96 / 64 | Lower utilization if other processes need VRAM. |
| DFlash2 | `method=dflash`, 7 draft tokens | Broadest coverage in the tests. Try 3 for many concurrent short turns. |
| Modalities | Text only | Images and video are outside this example's scope. |

## Model behavior

[Meta's recommended settings](https://dev.meta.ai/docs/muse-glimmer/settings) are temperature **1.0**, top-p **0.95** and top-k **64**. The example reads the checkpoint generation file, explicitly sets these three defaults and retains the model's stop tokens. Stopping on `<|eom|>` can truncate a turn between reasoning, commentary and calls.

The template defaults to xhigh. This example chooses **medium** for general agent work. Clients can request `low`, `medium`, `high` or `xhigh` per turn using `reasoning_effort`. Allow enough output tokens for reasoning as well as the answer. Enable streaming for long turns.

Use `muse` for both parsers with automatic tool choice. Glimmer 1.0's `muse_glimmer` mapping remains available. The 1.5 parser preserved the string ID `"1234"` in our tests where the old parser produced an integer. Client applications supply the function definitions, validate each call and decide whether it is safe to execute. Send the assistant's call and the matching `tool_call_id` back with the tool result. The example's [smoke test](../../examples/muse-glimmer-1.5/smoke.py) shows the exchange using a simulated response.

## Check responsiveness

A warm prefix can still wait behind another client's cold prompt. Compare `python3 smoke.py --mixed` before and after changing one scheduler setting. Run several trials at similar GPU load. Compare the worst warm wait, first visible output, cold wall time, reuse rates and correctness together. Short exact replies measure responsiveness. For sustained decode throughput, use longer generated outputs.
