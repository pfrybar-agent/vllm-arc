"""Preflight runs in the actual Intel image. It needs no XPU or weights."""

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import yaml

example = Path(__file__).resolve().parent.parent / "example"
if not example.is_dir():
    example = Path(__file__).resolve().parent.parent / "examples/muse-glimmer-1.5"
sys.path.insert(0, str(example))
from smoke import STRENGTHS, check, collect

cli = ArgumentParser()
cli.add_argument(
    "--tokenizer", type=Path, help="Optional local Glimmer metadata directory"
)
opts = cli.parse_args()
command = yaml.safe_load((example / "compose.yaml").read_text())["services"]["glimmer"][
    "command"
]


import vllm.platforms

# No XPU is passed through in this offline check. Select XPU defaults for CLI construction.
vllm.platforms.current_platform.device_type = "xpu"
from types import SimpleNamespace

from transformers import AutoTokenizer
from vllm.config.model import ModelConfig
from vllm.entrypoints.launchers.cli_args import (
    make_arg_parser,
    validate_parsed_serve_args,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager
from vllm.utils.argparse_utils import FlexibleArgumentParser

args = make_arg_parser(FlexibleArgumentParser()).parse_args(command)
validate_parsed_serve_args(args)
check(
    args.reasoning_parser == "muse"
    and args.tool_call_parser == "muse"
    and args.enable_auto_tool_choice,
    "parser configuration",
)
check(
    args.middleware == ["guard.LocalAuth"]
    and not args.enable_log_requests
    and not args.enable_log_outputs,
    "access or logging configuration",
)
check(
    args.enable_per_request_metrics and args.enable_prompt_tokens_details,
    "usage metrics",
)
check(args.prefix_cache_retention_interval == 2048, "retention")
check(args.long_prefill_token_threshold == 0, "scheduler")
print("PASS  Intel CLI flags, parser settings, metrics and logging")

import jinja2
from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
from vllm.renderers.hf import _iter_nodes_assign_var_or_elems

tree = jinja2.Environment().parse(
    "{% set ns.log = messages %}{% set local = messages %}"
)
check(
    [name for _, name in _iter_nodes_assign_var_or_elems(tree, "messages")]
    == ["messages", "local"],
    "namespace assignment detection",
)
check(
    "sym_int4" in QUANTIZATION_METHODS and args.quantization == "sym_int4",
    "missing Intel INT4",
)
check(
    args.speculative_config["method"] == "dflash"
    and args.speculative_config["quantization"] == "sym_int4",
    "draft setup",
)
check(
    args.max_model_len == 131072
    and args.max_num_seqs == 5
    and args.max_num_batched_tokens == 1024,
    "example settings",
)


class FixtureTokenizer:
    """Each character is one synthetic token, including inside framing markers."""

    def encode(self, text, **kwargs):
        return [ord(x) for x in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(x) for x in ids)

    def get_vocab(self):
        return {}


tok = FixtureTokenizer()
cfg = {}
if opts.tokenizer:
    tok = AutoTokenizer.from_pretrained(opts.tokenizer, local_files_only=True)
    cfg = json.loads((opts.tokenizer / "generation_config.json").read_text())
    check(
        set(cfg["eos_token_id"]) == {200001, 200008},
        "Unexpected generation stop tokens",
    )
    for marker, num in [("<|end_of_text|>", 200001), ("<|eot|>", 200008)]:
        check(
            tok.encode(marker, add_special_tokens=False) == [num],
            "unexpected token for " + marker,
        )
defaults = ModelConfig.get_diff_sampling_param(
    SimpleNamespace(
        generation_config=args.generation_config,
        override_generation_config=args.override_generation_config,
        try_get_generation_config=lambda: cfg.copy(),
    )
)
messages = [dict(role="user", content="Check my build.")]
tools = [
    dict(
        type="function",
        function=dict(
            name="lookup_build",
            description="Look up a build",
            parameters=dict(
                type="object",
                properties={"code": dict(type="string"), "limit": dict(type="integer")},
                required=["code", "limit"],
                additionalProperties=False,
            ),
        ),
    )
]
req = ChatCompletionRequest(
    model="glimmer", messages=messages, tools=tools, tool_choice="auto"
)
params = req.to_sampling_params(2048, defaults)
check(
    all(
        getattr(params, k) == v
        for k, v in {"temperature": 1.0, "top_p": 0.95, "top_k": 64}.items()
    ),
    "omitted request sampling parameters",
)
check(
    ChatCompletionRequest(model="glimmer", messages=messages, temperature=0)
    .to_sampling_params(2048, defaults)
    .temperature
    == 0,
    "client override",
)
for effort in (None, *STRENGTHS):
    probe = ChatCompletionRequest(
        model="glimmer", messages=messages, reasoning_effort=effort
    )
    kwargs = (
        probe.build_chat_params(None, "string")
        .with_defaults(args.default_chat_template_kwargs)
        .chat_template_kwargs
    )
    check(
        kwargs.get("reasoning_effort") == (effort or "medium"),
        "reasoning effort setting",
    )
    if opts.tokenizer:
        prompt = tok.apply_chat_template(messages, tokenize=False, **kwargs)
        expected = STRENGTHS[effort or "medium"]
        check(f"Reasoning strength: {expected}." in prompt, "effort override")
print("PASS  effective sampling and request overrides")
suffix = "<|start|>assistant"
prompt = (
    tok.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    if opts.tokenizer
    else "lookup_build " + suffix
)
check(
    prompt.endswith(suffix) and "lookup_build" in prompt,
    "template missing tools or assistant",
)
prompt_ids = tok.encode(prompt, add_special_tokens=False)


def call(value):
    return (
        ' to=lookup_build<|message|><atem:function_calls>\n<atem:invoke name="lookup_build">\n'
        '<atem:parameter name="code">' + value + "</atem:parameter>\n"
        '<atem:parameter name="limit">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
    )


think = " to=self<|message|>internal-test<|eom|>" + suffix
update = " to=commentary<|message|>Checking.<|eom|>" + suffix
end = " to=user<|message|>OK"


def factory(name):
    return ParserManager.get_parser(
        name, name, enable_auto_tools=True, model_name="glimmer"
    )


def parse(name, raw, step=0):
    p = factory(name)(tok, tools=req.tools)
    p.reasoning_parser.adjust_request(req)
    p.tool_parser.adjust_request(req)
    check(not req.skip_special_tokens, "special tokens stripped")
    token_ids = tok.encode(raw, add_special_tokens=False)
    if not step:
        reasoning, content, calls = p.parse(raw, req, True, token_ids)
        return (
            content or "",
            [(c.name, json.loads(c.arguments)) for c in (calls or [])],
            reasoning or "",
        )
    chunks = []
    for i in range(0, len(token_ids), step):
        piece = token_ids[i : i + step]
        delta = p.parse_delta(
            tok.decode(piece),
            piece,
            req,
            prompt_ids,
            finished=i + step >= len(token_ids),
        )
        if delta:
            chunks.append(delta)
    content = "".join(d.content or "" for d in chunks)
    reasoning = "".join(d.reasoning or "" for d in chunks)
    acts = {}
    for d in chunks:
        for tc in d.tool_calls or []:
            data = acts.setdefault(tc.index, ["", ""])
            if tc.function:
                data[0] += tc.function.name or ""
                data[1] += tc.function.arguments or ""
    return content, [(n, json.loads(a)) for n, a in acts.values()], reasoning


check(factory("muse_glimmer") is not None, "legacy parser registration")
expected = [("lookup_build", {"code": "1234", "limit": 2})]
for step in (0, 1, 7, 128):
    for raw, answer, actions in [
        (think + end, "OK", []),
        (
            think
            + ' to=self<|message|><atem:invoke name="lookup_build">x</atem:invoke><|eom|>'
            + suffix
            + end,
            "OK",
            [],
        ),
        (think + call("1234"), "", expected),
        (think + update + call("1234"), "Checking.", expected),
        (
            think + call("1234") + "<|eom|>" + suffix + call("x"),
            "",
            expected + [("lookup_build", dict(code="x", limit=2))],
        ),
    ]:
        content, calls, reasoning = parse("muse", raw, step)
        check(
            content == answer and calls == actions and "internal-test" in reasoning,
            f"Parser fixture {step}: {content!r}, calls={calls!r}, reasoning separated={bool(reasoning)}",
        )
print(
    "PASS  Muse full and streamed responses, string and integer arguments, commentary and parallel calls"
)

# Use the image's actual OpenAI serializers for synthetic output tokens.
# This test exercises the chat endpoints' output path, without starting an engine.
import asyncio
import io
import time

from vllm.entrypoints.chat_utils import _postprocess_messages
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.outputs import CompletionOutput, RequestOutput


async def check_serializers():
    service = object.__new__(OpenAIServingChat)
    service.parser_cls = factory("muse")
    service.model_config = None
    service.response_role = "assistant"
    service.enable_auto_tools = True
    service.enable_log_outputs = False
    service.enable_log_deltas = False
    service.request_logger = None
    service.enable_prompt_tokens_details = True
    service.enable_per_request_metrics = True
    service.enable_force_include_usage = False
    service._include_reasoning_tokens_details = True
    service.system_fingerprint = None
    service.chat_template = None
    service.chat_template_content_format = "string"
    service.default_chat_template_kwargs = args.default_chat_template_kwargs
    for stream in (False, True):
        for raw, expect_call in ((think + end, False), (think + call("1234"), True)):
            request = ChatCompletionRequest(
                model="glimmer",
                messages=messages,
                tools=tools,
                tool_choice="auto",
                stream=stream,
                return_prompt_text=True,
                stream_options={"include_usage": True} if stream else None,
            )
            parser = service._make_parser(request, tok, {})
            parser.reasoning_parser.adjust_request(request)
            parser.tool_parser.adjust_request(request)

            async def results():
                ids = tok.encode(raw, add_special_tokens=False)
                size = 4 if stream else len(ids)
                for i in range(0, len(ids), size):
                    finish = i + size >= len(ids)
                    part = ids[i : i + size]
                    out = CompletionOutput(
                        0,
                        tok.decode(part),
                        part,
                        None,
                        None,
                        finish_reason="stop" if finish else None,
                    )
                    timing = SimpleNamespace(
                        queued_ts=1.0,
                        scheduled_ts=1.1,
                        first_token_ts=1.2,
                        last_token_ts=1.7,
                    )
                    yield RequestOutput(
                        "demo",
                        prompt,
                        prompt_ids,
                        None,
                        [out],
                        finish,
                        metrics=timing,
                        num_cached_tokens=0,
                    )

            gen_args = (
                request,
                results(),
                "demo",
                "glimmer",
                messages,
                tok,
                RequestResponseMetadata(request_id="demo"),
            )
            if stream:
                output = "".join(
                    [
                        chunk
                        async for chunk in service.chat_completion_stream_generator(
                            *gen_args
                        )
                    ]
                )
            else:
                result = await service.chat_completion_full_generator(
                    *gen_args, parser=parser
                )
                output = result.model_dump_json(exclude_none=True)
            row = collect(io.BytesIO(output.encode()), stream, time.monotonic())
            check(
                row["reasoning_chars"] and row["prompt"] == prompt,
                "channel or prompt rendering",
            )
            if expect_call:
                (item,) = row["calls"]
                check(
                    item["id"]
                    and json.loads(item["function"]["arguments"]) == expected[0][1],
                    "invalid serialized tool call",
                )
                transcript = messages + [
                    dict(role="assistant", tool_calls=[item], content=""),
                    dict(role="tool", tool_call_id=item["id"], content="demo-result"),
                ]
                _postprocess_messages(transcript)
                if not opts.tokenizer:
                    continue
                follow = tok.apply_chat_template(
                    transcript, tools=tools, tokenize=False, add_generation_prompt=True
                )
                check(
                    '<tool_output name="lookup_build">' in follow
                    and "demo-result" in follow,
                    "tool result binding",
                )
            else:
                check(
                    row["text"] == "OK" and not row["calls"],
                    "chat serialization mismatch",
                )


asyncio.run(check_serializers())
print("PASS  OpenAI JSON and SSE serializers, auto tool IDs and timing fields")

if opts.tokenizer:
    print(
        "PASS  local tokenizer, stop tokens, effort rendering and tool-result template"
    )

from fastapi import FastAPI
from starlette.responses import PlainTextResponse
from starlette.testclient import TestClient
from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware

app = FastAPI()


async def ready(request):
    return PlainTextResponse("ok")


for path in ["/health", "/v1/models", "/metrics"]:
    app.add_route(path, ready)
os.environ["VLLM_API_KEY"] = "offline-fixture-" + "x" * 40
init_entrypoints_middleware(args, app, ("generate",))
with TestClient(app) as client:
    for path in ["/health", "/v1/models", "/metrics"]:
        for value, status in [
            ("", 401),
            ("Bearer wrong", 401),
            ("Bearer " + os.environ["VLLM_API_KEY"], 200),
        ]:
            check(
                client.get(path, headers={"Authorization": value}).status_code
                == status,
                "API guard",
            )
print(
    "PASS  guard on health, metrics and models with valid, invalid and missing credentials"
)
