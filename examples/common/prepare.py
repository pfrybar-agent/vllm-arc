"""Prepare private Compose files as the non-root user who will run the server."""

import os
import secrets
import stat
from pathlib import Path


def prepare(root: Path, *caches: Path):
    os.umask(0o077)
    if os.getuid() == 0:
        raise SystemExit("Run as your own non-root account.")
    render = sorted(Path("/dev/dri").glob("renderD*"))
    cards = sorted(Path("/dev/dri").glob("card*"))
    if not render:
        raise SystemExit("No render device found. Run this on the Intel GPU host.")
    env = root / ".env"
    if not env.exists():
        render_gid = render[0].stat().st_gid
        video_gid = cards[0].stat().st_gid if cards else render_gid
        # Compose rejects repeated group_add entries on render-only hosts.
        if video_gid == render_gid:
            video_gid = os.getgid()
        if video_gid == render_gid:
            raise SystemExit(
                "The GPU and primary groups coincide. Copy .env.example to .env, "
                "set your IDs and remove the second group_add entry before rerunning setup."
            )
        replacements = {
            "ARC_UID": os.getuid(),
            "ARC_GID": os.getgid(),
            "ARC_RENDER_GID": render_gid,
            "ARC_VIDEO_GID": video_gid,
        }
        with env.open("x") as out:
            for line in (root / ".env.example").read_text().splitlines():
                key = line.partition("=")[0]
                print(
                    f"{key}={replacements[key]}" if key in replacements else line,
                    file=out,
                )
    for directory in caches:
        directory.mkdir(parents=True, exist_ok=True)
        if not os.access(directory, os.W_OK | os.X_OK):
            raise SystemExit(
                f"Cache directory must be writable by the current user: {directory}"
            )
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
