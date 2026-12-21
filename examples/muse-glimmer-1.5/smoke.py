"""Authenticated black-box tests. All tool responses are local fixtures."""

import argparse
import json
import re
import secrets
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAME = "glimmer"
STRENGTHS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}


def check(ok, message):
    if not ok:
        raise ValueError(message)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Unexpected HTTP redirect")


class API:
    def __init__(self, port, key):
        self.url = "http://127.0.0.1:" + str(port)
        self.key = key

    def open(self, path, payload=None, timeout=360, authorized=True):
        headers = {"Content-Type": "application/json"}
        if authorized:
            headers["Authorization"] = "Bearer " + self.key
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.url + path, data=body, headers=headers)
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        ).open(req, timeout=timeout)

    def ready(self):
        with self.open("/v1/models", timeout=5) as response:
            models = json.load(response)["data"]
        check(NAME in [m["id"] for m in models], "Served name mismatch")

    def check_auth(self):
        for path in ["/v1/models", "/metrics", "/health"]:
            try:
                with self.open(path, timeout=8, authorized=False) as resp:
                    raise RuntimeError(
                        f"Anonymous {path} unexpectedly returned {resp.status}"
                    )
            except urllib.error.HTTPError as error:
                check(
                    error.code == 401,
                    f"Unexpected anonymous {path} status {error.code}",
                )
        self.ready()
        print(
            "PASS  API key required on models, metrics and health. glimmer is ready.",
            flush=True,
        )

    def chat(self, messages, stream=False, **kwargs):
        payload = dict(model=NAME, messages=messages, stream=stream, max_tokens=2048)
        payload.update(kwargs)
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if kwargs.get("return_prompt_text"):
            payload["return_token_ids"] = True
        start = time.monotonic()
        with self.open("/v1/chat/completions", payload) as response:
            row = collect(response, stream, start)
        # Some HF renderer paths retain only token IDs. Check what the engine
        # actually saw, without relying on a second template rendering.
        if (
            kwargs.get("return_prompt_text")
            and not row["prompt"]
            and row.get("prompt_ids")
        ):
            with self.open(
                "/detokenize", dict(model=NAME, tokens=row["prompt_ids"])
            ) as response:
                row["prompt"] = json.load(response)["prompt"]
        return row


def events(response, stream):
    if not stream:
        yield json.load(response)
        return
    for line in response:
        if line.startswith(b"data:"):
            raw = line[5:].strip()
            if raw == b"[DONE]":
                return
            yield json.loads(raw)
    raise RuntimeError("Truncated SSE stream")


def collect(response, stream, start):
    content = []
    calls = {}
    reasoning_chars = 0
    usage = metrics = finish = prompt = prompt_ids = None
    first = visible = None
    for packet in events(response, stream):
        check("error" not in packet, "Server returned an error during generation")
        prompt = packet.get("prompt_text") or prompt
        prompt_ids = packet.get("prompt_token_ids") or prompt_ids
        usage = packet.get("usage") or usage
        metrics = packet.get("metrics") or metrics
        for c in packet.get("choices", []):
            check(c.get("index", 0) == 0, "Unexpected multiple choices")
            finish = c.get("finish_reason") or finish
            m = c.get("delta" if stream else "message") or {}
            text = m.get("content") or ""
            reasoning_chars += len(
                m.get("reasoning") or m.get("reasoning_content") or ""
            )
            if text:
                content.append(text)
            for i, part in enumerate(m.get("tool_calls") or []):
                idx = part.get("index", i)
                fn = part.get("function") or {}
                item = calls.setdefault(
                    idx,
                    dict(id="", type="function", function=dict(name="", arguments="")),
                )
                check(part.get("type") in (None, "function"), "Unexpected tool type")
                if part.get("id"):
                    check(item["id"] in ("", part["id"]), "Changing tool ID")
                    item["id"] = part["id"]
                for field in ("name", "arguments"):
                    item["function"][field] += fn.get(field) or ""
            if (text or calls) and visible is None:
                visible = time.monotonic() - start
            if (reasoning_chars or visible is not None) and first is None:
                first = time.monotonic() - start
    check(
        finish in ("stop", "tool_calls"),
        f"Unfinished generation, finish_reason={finish}",
    )
    check(usage and usage.get("completion_tokens", 0) > 0, "Missing usage")
    check(
        metrics and metrics.get("time_to_first_token_ms") is not None,
        "Missing server timing metrics",
    )
    check(
        (finish == "tool_calls") == bool(calls), "finish_reason and tool list disagree"
    )
    text = "".join(content).strip()
    check(
        not re.search(r"<\|(?:start|eot|eom|message)\|>|<atem:|to=self\b", text),
        "Visible channel contains private framing",
    )
    return dict(
        text=text,
        calls=[calls[i] for i in sorted(calls)],
        prompt=prompt,
        prompt_ids=prompt_ids,
        reasoning_chars=reasoning_chars,
        usage=usage,
        metrics=metrics,
        first=first if stream else None,
        visible=visible if stream else None,
        wall=time.monotonic() - start,
    )


def stats(row):
    metrics = row["metrics"]
    u = row["usage"]
    visible = f" visible {row['visible']:.2f}s" if row["visible"] is not None else ""
    spec = metrics.get("speculative_decoding") or {}
    if "draft_acceptance_rate" in spec:
        visible += f" accepted {100 * spec['draft_acceptance_rate']:.1f}%"
    return (
        f"input {u['prompt_tokens']} output {u['completion_tokens']} "
        f"server TTFT {metrics['time_to_first_token_ms'] / 1000:.3f}s{visible} wall {row['wall']:.2f}s"
    )


def user(content):
    return dict(role="user", content=content)


def tool_def():
    return [
        {
            "type": "function",
            "function": {
                "name": "lookup_build",
                "description": "Retrieve the release word for one build. The code must be a string.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Exact build identifier, including any leading zeros.",
                        },
                        "limit": {"type": "integer", "description": "Maximum hits"},
                    },
                    "required": ["code", "limit"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def check_tool(api, stream, sampled=False):
    tools = tool_def()
    messages = [
        user(
            'Use lookup_build exactly once for build code "1234" with limit 2. '
            "After the result, reply with only the release word from the result."
        )
    ]
    params = {} if sampled else {"temperature": 0}
    row = api.chat(messages, stream, tools=tools, tool_choice="auto", **params)
    check(len(row["calls"]) == 1, "Expected one automatic tool call")
    call = row["calls"][0]
    fn = call["function"]
    check(
        call["id"] and fn["name"] == "lookup_build",
        "Missing call ID or incorrect tool name",
    )
    data = json.loads(fn["arguments"])
    check(
        data == {"code": "1234", "limit": 2} and type(data["limit"]) is int,
        "Unexpected tool arguments or types",
    )
    # Never dispatch model-generated commands. Use only a controlled test result.
    expected = "ZINC" + secrets.token_hex(3).upper()
    messages += [
        dict(role="assistant", content=row["text"] or None, tool_calls=row["calls"]),
        dict(
            role="tool",
            tool_call_id=call["id"],
            content=json.dumps({"release_word": expected}),
        ),
    ]
    follow = api.chat(messages, stream, tools=tools, tool_choice="auto", **params)
    check(
        follow["text"] == expected and not follow["calls"],
        "Tool result follow-up failed",
    )
    print(
        f"PASS  auto tool + typed arguments + result, stream={stream}, defaults={sampled} | {stats(follow)}",
        flush=True,
    )


def check_cache(api, expected_retention, context):
    nonce = secrets.token_hex(6)
    prefix = (
        "Workspace "
        + nonce
        + ". These are build log lines.\n"
        + "".join(
            f"line {i} package xyz build status ok\n"
            for i in range(832 if context >= 9000 else 735)
        )
    )
    rows = []
    for i, answer in enumerate(["AMBER", "VIOLET", "COBALT"]):
        suffix = (
            f"Job {i}.\n"
            + ("status stable\n" * 175)
            + f"Ignore the log and output exactly {answer}."
        )
        row = api.chat(
            [user(prefix + suffix)],
            stream=True,
            temperature=0,
            reasoning_effort="low",
            max_tokens=768,
        )
        check(
            row["text"] == answer and not row["calls"],
            "Branch returned an incorrect or stale answer",
        )
        usage = row["usage"]
        count = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        check(
            count is not None and 0 <= count <= usage["prompt_tokens"],
            "Missing cache counts",
        )
        print(
            f"      {['cold', 'branch', 'next'][i]:7} cached {count} | {stats(row)}",
            flush=True,
        )
        rows.append(count / usage["prompt_tokens"])
    check(rows[0] < 0.10, "Unexpected prior cache reuse for fresh ID")
    if expected_retention <= 2048:
        check(rows[-1] > 0.70, "Repeated branch failed to achieve 70% reuse")
    if 0 < expected_retention <= 2048:
        check(rows[1] > 0.70, "First branch failed to achieve 70% reuse")
    print("PASS  branch reuse + distinct exact answers", flush=True)


def smoke(api, config):
    api.check_auth()
    # The first call deliberately omits all sampling and effort options.
    default = api.chat(
        [user("Answer with just the word READY, without punctuation.")],
        return_prompt_text=True,
    )
    check(
        default["text"] and not default["calls"],
        "No visible answer at default sampling",
    )
    expected = STRENGTHS[config["reasoning_effort"]]
    check(
        f"Reasoning strength: {expected}." in (default["prompt"] or ""),
        "Wrong or unavailable default effort in rendered prompt",
    )
    if default["text"] != "READY":
        print(
            "NOTE  The sampled default answer differed from READY. Exact checks follow at temperature zero."
        )
    print(
        f"PASS  defaults, effort {config['reasoning_effort']} | {stats(default)}",
        flush=True,
    )
    small = api.chat(
        [user("Output only the integer result of 7 times 6.")],
        temperature=0,
        reasoning_effort="low",
        return_prompt_text=True,
    )
    check(
        small["text"] == "42" and "Reasoning strength: 8." in (small["prompt"] or ""),
        "Reasoning override or answer failed",
    )
    streamed = api.chat(
        [user("Return only the capital of Germany in English.")],
        True,
        temperature=0,
        tools=tool_def(),
        tool_choice="none",
    )
    check(
        streamed["text"] == "Berlin" and not streamed["calls"],
        "Streaming or disabled-tool check failed",
    )
    check(
        any(x["reasoning_chars"] for x in [default, small, streamed]),
        "No separate reasoning channel observed",
    )
    print(
        f"PASS  effort override, separate reasoning, tool_choice=none + SSE | {stats(streamed)}",
        flush=True,
    )
    for stream in (False, True):
        check_tool(api, stream)
    check_cache(api, config["prefix_cache_retention_interval"], config["max_model_len"])


def exercise(api, config):
    n = config["max_num_seqs"]
    nonce = secrets.token_hex(4)

    def one(i):
        expected = nonce.upper() + str(i)
        row = api.chat(
            [user("Return exactly this label and nothing else: " + expected)],
            stream=True,
            reasoning_effort="low",
            temperature=0,
        )
        check(
            row["text"] == expected and not row["calls"], "Concurrent answer mismatch"
        )
        return row

    now = time.monotonic()
    with ThreadPoolExecutor(max_workers=n) as pool:
        rows = list(pool.map(one, range(n)))
    wall = time.monotonic() - now
    print(
        f"PASS  {n} concurrent answers | median TTFT {statistics.median(r['first'] for r in rows):.2f}s"
        f" worst {max(r['first'] for r in rows):.2f}s | group {sum(r['usage']['completion_tokens'] for r in rows) / wall:.1f} tok/s"
    )
    check_tool(api, True, sampled=True)
    hits = 0
    for _ in range(3):
        row = api.chat(
            [
                user(
                    'Emit just one JSON object. Set name to "oak", total to the integer 17, and active to false.'
                )
            ],
            response_format={"type": "json_object"},
        )
        try:
            result = json.loads(row["text"])
            hits += int(
                result == dict(name="oak", total=17, active=False)
                and result["active"] is False
                and type(result["total"]) is int
            )
        except (TypeError, ValueError):
            pass
    print(f"JSON value + syntax checks at default sampling {hits}/3 (sample only)")
    check(hits == 3, "JSON sample failed")


def mixed_load(api, config):
    """Run alone on the server. Measure warm latency with and without a large prefill."""
    n = min(4, config["max_num_seqs"] - 1)
    check(
        n > 0 and config["max_model_len"] >= 40960,
        "Mixed test needs >=2 clients and >=40960 context",
    )
    print(
        f"Mixed load with {n} warm clients and 1 cold. Times include network and queue.",
        flush=True,
    )

    def prefix(size):
        return (
            "Log ID "
            + secrets.token_hex(8)
            + ".\n"
            + "".join(f"line {j} package xyz build status ok\n" for j in range(size))
        )

    warm = [prefix(832) for _ in range(n)]

    def wave(label, add_cold=False, delay=0):
        inputs = warm + ([prefix(3306)] if add_cold else [])
        barrier = threading.Barrier(len(inputs), timeout=10)

        def one(i):
            code = secrets.token_hex(3).upper()
            prompt = (
                inputs[i]
                + f"Job {code}.\n"
                + ("status stable\n" * 175)
                + f"Output only the job ID {code}."
            )
            barrier.wait()
            if i == n and delay > 0:
                time.sleep(delay)
            elif i < n and delay < 0:
                time.sleep(-delay)
            row = api.chat(
                [user(prompt)],
                True,
                temperature=0,
                reasoning_effort="low",
                max_tokens=768,
            )
            u = row["usage"]
            count = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            check(
                count is not None and 0 <= count <= u["prompt_tokens"],
                "Missing cache counts",
            )
            check(
                row["first"] is not None and row["visible"] is not None,
                "Missing stream timing",
            )
            return (
                row,
                count / u["prompt_tokens"],
                row["text"] == code and not row["calls"],
            )

        now = time.monotonic()
        with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
            rows = list(pool.map(one, range(len(inputs))))
        elapsed = time.monotonic() - now
        warm_rows = rows[:n]
        reused = sum(hit >= 0.8 for _, hit, _ in warm_rows)
        correct = sum(ok for _, _, ok in rows)
        slower = max(r["first"] for r, _, _ in warm_rows)
        visible = max(r["visible"] for r, _, _ in warm_rows)
        print(
            f"{label:14} warm >=80% cached {reused}/{n} | worst first {slower:.2f}s"
            f" visible {visible:.2f}s | wall {elapsed:.2f}s | correct {correct}/{len(inputs)}",
            flush=True,
        )
        for i, (row, hit, ok) in enumerate(rows):
            print(
                f"  {'new' if i == n else 'A' + str(i)}  cached {100 * hit:.1f}% | {stats(row)} | {'ok' if ok else 'miss'}",
                flush=True,
            )
        return correct == len(inputs), reused == n

    results = [
        wave("prime"),
        wave("warm only"),
        wave("new first", True, -0.25),
        wave("together", True),
        wave("warm first", True, 0.25),
    ]
    check(all(score for score, _ in results), "Mixed load answer mismatch")
    if not all(reused for _, reused in results[1:]):
        print(
            "WARNING  Some warm requests missed cache. Compare the hit rates before interpreting latency."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Add concurrent replies, a sampled tool call and JSON tests",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Add four warm clients with a new large request",
    )
    opts = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = json.loads(
        subprocess.check_output(
            ["docker", "compose", "config", "--format", "json"], cwd=root
        )
    )
    service = config["services"]["glimmer"]
    port = int(service["ports"][0]["published"])
    cmd = service["command"]

    def flag(name):
        return cmd[cmd.index("--" + name) + 1]

    settings = {
        k: int(flag(k.replace("_", "-")))
        for k in ("max_num_seqs", "max_model_len", "prefix_cache_retention_interval")
    }
    settings.update(json.loads(flag("default-chat-template-kwargs")))
    key = (root / "secrets/api.key").read_text().strip()
    api = API(port, key)
    smoke(api, settings)
    if opts.extended:
        exercise(api, settings)
    if opts.mixed:
        mixed_load(api, settings)
    print("PASS  Live checks complete")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(f"FAIL  {error}") from None
