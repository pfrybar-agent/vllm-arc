"""Validate Qwen CLI settings offline. Optionally exercise pinned, local HF metadata."""

import argparse
import json
from pathlib import Path

import vllm.platforms
import yaml

# CLI validation on a build host without an XPU.
vllm.platforms.current_platform.device_type = "xpu"

from vllm.entrypoints.launchers.cli_args import (
    make_arg_parser,
    validate_parsed_serve_args,
)
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.models import ModelRegistry
from vllm.parser.parser_manager import ParserManager
from vllm.utils.argparse_utils import FlexibleArgumentParser


def validate_config():
    root = Path(__file__).resolve().parents[1]
    service = yaml.safe_load(
        (root / "examples/qwen3.8-27b-int4/compose.yaml").read_text()
    )["services"]["qwen"]
    command = service["command"]
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(command)
    validate_parsed_serve_args(args)
    assert command[0] == "RedHatAI/Qwen3.8-27B-INT4"
    assert args.served_model_name == ["qwen3.8-27b"]
    assert service["healthcheck"]["test"][-1] == args.served_model_name[0]
    assert args.quantization is None and args.speculative_config is None
    assert args.max_model_len == 200000 and args.max_num_seqs == 4
    assert args.gpu_memory_utilization == 0.95
    assert args.enable_prefix_caching and args.enable_prompt_tokens_details
    assert args.middleware == ["guard.LocalAuth"] and not args.trust_remote_code
    assert args.enable_auto_tool_choice and args.tool_call_parser == "qwen3_coder"
    assert args.reasoning_parser == "qwen3"
    assert args.default_chat_template_kwargs == {
        "reasoning_effort": "medium",
        "preserve_thinking": True,
    }
    assert get_quantization_config("compressed-tensors")
    assert "Qwen3_5ForConditionalGeneration" in ModelRegistry.get_supported_archs()
    factory = ParserManager.get_parser(
        args.tool_call_parser,
        args.reasoning_parser,
        enable_auto_tools=True,
        model_name=command[0],
    )
    assert factory
    print("PASS  Qwen CLI, model, compressed-tensors and parser registration")
    return args, factory


def validate_metadata(directory, args, factory):
    from transformers import AutoTokenizer
    from vllm.config.model import ModelConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    model = ModelConfig(
        model=str(directory), tokenizer=str(directory), max_model_len=args.max_model_len
    )
    assert model.quantization == "compressed-tensors"
    ModelRegistry.resolve_model_cls(model.hf_config.architectures, model)
    print("PASS  model metadata", model.quantization, model.dtype, model.max_model_len)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find a build",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        }
    ]
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "Ready",
            "reasoning_content": "fixture-previous-turn",
        },
        {"role": "user", "content": "Look up build XYZ"},
    ]
    kwargs = args.default_chat_template_kwargs

    def render(**options):
        return tok.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True, **options
        )

    prompt = render(**kwargs)
    assert "lookup" in prompt and "fixture-previous-turn" in prompt
    assert "fixture-previous-turn" not in render(
        **{**kwargs, "preserve_thinking": False}
    )
    assert prompt != render(**{**kwargs, "reasoning_effort": "low"})
    request = ChatCompletionRequest(
        model=args.served_model_name[0],
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )
    raw = "Test.</think>\n\n<tool_call>\n<function=lookup>\n<parameter=code>\nXYZ\n</parameter>\n</function>\n</tool_call>"
    tokens = tok.encode(raw, add_special_tokens=False)
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    reasoning, _, calls = factory(tok, tools=request.tools).parse(
        raw, request, True, tokens
    )
    assert reasoning.strip() == "Test."
    assert (
        len(calls) == 1
        and calls[0].name == "lookup"
        and json.loads(calls[0].arguments) == {"code": "XYZ"}
    )
    for size in (1, 4, 16):
        parser = factory(tok, tools=request.tools)
        name = arguments = ""
        for start in range(0, len(tokens), size):
            part = tokens[start : start + size]
            delta = parser.parse_delta(
                tok.decode(part),
                part,
                request,
                prompt_ids,
                finished=start + size >= len(tokens),
            )
            if delta:
                for call in delta.tool_calls or []:
                    if call.function:
                        name += call.function.name or ""
                        arguments += call.function.arguments or ""
        assert name == "lookup" and json.loads(arguments) == {"code": "XYZ"}
    print(
        "PASS  Qwen chat template, preserved history, reasoning and simulated tool calls (full and streaming)"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--metadata", type=Path, help="Local Red Hat config and tokenizer directory"
    )
    opts = cli.parse_args()
    args, factory = validate_config()
    if opts.metadata:
        validate_metadata(opts.metadata, args, factory)
