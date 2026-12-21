"""Keep the entire HTTP surface private, including metrics and health."""

import os
import secrets


class LocalAuth:
    def __init__(self, app):
        self.app = app
        key = os.environ["VLLM_API_KEY"]
        if len(key) < 32:
            raise RuntimeError("Missing or short service credential")
        self.key = key.encode("ascii")

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        if kind == "http":
            values = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
            scheme, _, token = (values[0] if len(values) == 1 else b"").partition(b" ")
            if scheme.lower() != b"bearer" or not secrets.compare_digest(
                token, self.key
            ):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"www-authenticate", b"Bearer"),
                            (b"content-type", b"application/json"),
                        ],
                    }
                )
                await send(
                    {"type": "http.response.body", "body": b'{"error":"Unauthorized"}'}
                )
                return
        return await self.app(scope, receive, send)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    token = Path("/run/secrets/api_key").read_text().strip()
    if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
        sys.exit("Invalid API key file")
    os.environ["VLLM_API_KEY"] = token
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(Path(__file__).parent), os.environ.get("PYTHONPATH")))
    )
    os.execvp("vllm", ["vllm", "serve", *sys.argv[1:]])
