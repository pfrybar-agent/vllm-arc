"""Prepare private Compose files as the non-root user who will run the server."""

import os
import secrets
import stat
from pathlib import Path

root = Path(__file__).resolve().parent
os.umask(0o077)
if os.getuid() == 0:
    raise SystemExit("Run as your own non-root account.")
render = sorted(Path("/dev/dri").glob("renderD*"))
cards = sorted(Path("/dev/dri").glob("card*"))
if not render:
    raise SystemExit("No render device found. Run this on the Intel GPU host.")
env = root / ".env"
if not env.exists():
    replacements = {
        "ARC_UID": os.getuid(),
        "ARC_GID": os.getgid(),
        "ARC_RENDER_GID": render[0].stat().st_gid,
        "ARC_VIDEO_GID": (cards or render)[0].stat().st_gid,
    }
    with env.open("x") as out:
        for line in (root / ".env.example").read_text().splitlines():
            key = line.partition("=")[0]
            print(
                f"{key}={replacements[key]}" if key in replacements else line, file=out
            )
(root / ".cache").mkdir(exist_ok=True)
(root / "secrets").mkdir(exist_ok=True)
key = root / "secrets/api.key"
if not key.exists():
    with key.open("x") as out:
        print(secrets.token_urlsafe(36), file=out)
st = key.lstat()
if (
    not stat.S_ISREG(st.st_mode)
    or st.st_uid != os.getuid()
    or stat.S_IMODE(st.st_mode) != 0o600
):
    raise SystemExit(f"Expected an owner-only 0600 key file at {key}")
print(
    "Ready. Check local paths in .env before starting. Existing settings and key preserved."
)
