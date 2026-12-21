"""Run only inside the container. Docker captures stdout, so never print the key."""

import json
import sys
import urllib.request
from pathlib import Path

key = Path("/run/secrets/api_key").read_text().strip()
url = "http://127.0.0.1:8000"
headers = {"Authorization": "Bearer " + key}
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(
    urllib.request.Request(url + "/health", headers=headers), timeout=4
) as response:
    if response.status != 200:
        raise SystemExit(1)
with opener.open(
    urllib.request.Request(url + "/v1/models", headers=headers), timeout=4
) as response:
    raise SystemExit(
        0 if any(m["id"] == sys.argv[1] for m in json.load(response)["data"]) else 1
    )
