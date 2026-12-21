"""Install the backport only against the exact source files we tested."""

import hashlib
import shutil
import subprocess
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VLLM = Path(find_spec("vllm").origin).parent
SOURCE = {
    "renderers/hf.py": "ed79926358b7c6b6df08cc2c9dbee44b6508e5281ce860c750111d0864c3bb0d",
    "model_executor/layers/quantization/sym_int4.py": "0651131666caa3597f1db50c429ed24c3c2aea8bdde5ede40bd648ec61d20fdc",
    "reasoning/__init__.py": "df1742649d1f557d3617ea8bd265c6d53e96762325c94fa3e6e602efa644bfd8",
    "tool_parsers/__init__.py": "dce4b4d6c68f3b3a0ec4ed6ae9dc5b07b55d1ce004530bc2d958a25170ff71a5",
}
VENDORED = {
    "tool_parsers/schema_types.py": "c5e7ec6c2bfe573d9c7552d8ff81023610154a09eec8d59f3a550c92daa6bb87",
    "reasoning/muse_reasoning_parser.py": "e5be1cdd7e39115a3472e9fa73d8d74c60b6f3c484feb66c1ca6e8ea68e51f96",
    "tool_parsers/muse_tool_parser.py": "f8986af583fc8d3680a652d362e3bb2a40036b58c34244c06ab3d6bba6caf001",
}


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(
            f"Unexpected source at {path}. Review the patch before upgrading."
        )


def install():
    vendor = ROOT / "vendor/vllm"
    for name, expected in SOURCE.items():
        verify(VLLM / name, expected)
    for name, expected in VENDORED.items():
        verify(vendor / Path(name).name, expected)
        if (VLLM / name).exists():
            raise RuntimeError(f"Refusing to overwrite {name}")
    for name in VENDORED:
        shutil.copyfile(vendor / Path(name).name, VLLM / name)
    for patch in ("intel.patch", "muse.patch"):
        subprocess.run(
            [
                "patch",
                "-p1",
                "--batch",
                "--forward",
                "--fuzz=0",
                "-i",
                str(ROOT / "patches" / patch),
            ],
            cwd=VLLM,
            check=True,
        )
    for name in (*SOURCE, *VENDORED):
        path = VLLM / name
        path.chmod(0o644)
        compile(path.read_bytes(), name, "exec")


if __name__ == "__main__":
    install()
