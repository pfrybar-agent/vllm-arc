"""Check local authentication, model discovery and an automatic tool round trip."""

import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "qwen3.8-27b"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    endpoint = subprocess.check_output(
        ["docker", "compose", "port", "qwen", "8000"], cwd=ROOT, text=True
    ).strip()
    host, port = endpoint.rsplit(":", 1)
    if host != "127.0.0.1" or not port.isdigit():
        raise SystemExit("Expected the Compose service on IPv4 loopback")
    base = "http://" + endpoint + "/v1"
    key = (ROOT / "secrets/api.key").read_text().strip()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(path, payload=None):
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(base + path, data, headers)
        with client.open(req, timeout=240) as response:
            return json.load(response)

    try:
        with client.open(base + "/models", timeout=10):
            raise SystemExit("Anonymous access unexpectedly allowed")
    except urllib.error.HTTPError as exc:
        if exc.code != 401:
            raise
    if MODEL not in [row["id"] for row in request("/models")["data"]]:
        raise SystemExit("Unexpected model name")
    print("PASS  authentication and model name", flush=True)

    messages = [
        {
            "role": "user",
            "content": "Use lookup to fetch build XYZ. Reply with only its eight-digit build number.",
        }
    ]
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Find a build number by code.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }

    def chat():
        return request(
            "/chat/completions",
            dict(
                model=MODEL,
                messages=messages,
                tools=[tool],
                tool_choice="auto",
                temperature=0,
                max_tokens=2048,
            ),
        )["choices"][0]

    first = chat()
    assistant = first["message"]
    calls = assistant.get("tool_calls") or []
    if first["finish_reason"] != "tool_calls" or len(calls) != 1:
        raise SystemExit("Expected one automatic tool call")
    call = calls[0]
    fn = call["function"]
    if (
        not call.get("id")
        or fn["name"] != "lookup"
        or json.loads(fn["arguments"]) != {"code": "XYZ"}
    ):
        raise SystemExit("Tool call failed the ID, name or argument check")
    print("PASS  automatic tool selection and arguments", flush=True)

    # Return a known fixture. No generated code or external tools are executed.
    messages.extend(
        [
            {
                "role": "assistant",
                "content": assistant.get("content") or "",
                "tool_calls": calls,
                "reasoning_content": assistant.get("reasoning")
                or assistant.get("reasoning_content")
                or "",
            },
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": '{"number":"81240735"}',
            },
        ]
    )
    final = chat()
    if (
        final["finish_reason"] != "stop"
        or (final["message"].get("content") or "").strip() != "81240735"
    ):
        raise SystemExit("Expected the exact build number in the final answer")
    print("PASS  simulated tool response and final answer")


if __name__ == "__main__":
    main()
