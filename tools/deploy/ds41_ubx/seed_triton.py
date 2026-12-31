"""Snapshot this machine's role-specific Triton caches after seed.py."""
import json
import shutil
import tempfile
from pathlib import Path


def snapshot(root):
    target = root / "startup_seed"
    if target.exists():
        raise FileExistsError("Existing startup_seed retained")
    runtime = (root / "runtime").resolve()
    seed = root / "static_kernel_seed"
    index, = (seed / "static_kernel_cache").glob("*957bx.json")
    decode_dirs = set()
    for value in json.loads(index.read_text()).values():
        path = Path(value).resolve(strict=True)
        if path.parents[3] != runtime or not path.parents[2].name.isdigit():
            raise ValueError("Static kernel belongs to a different runtime")
        if (seed / path.parent.name / path.name).read_bytes() != path.read_bytes():
            raise ValueError("Static kernel differs from seed")
        decode_dirs.add(path.parents[2])
    decode, = decode_dirs
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "cache"
        for port in sorted(runtime.iterdir()):
            triton = port / "triton"
            if port.name.isdigit() and triton.is_dir():
                role = "decode" if port == decode else "prefill"
                shutil.copytree(triton, stage / role / "triton", dirs_exist_ok=True)
        for role in ("decode", "prefill"):
            if not (stage / role / "triton").is_dir():
                raise ValueError(f"Missing {role} cache")
        stage.rename(target)


if __name__ == "__main__":
    snapshot(Path("/opt/tiger/merlin-pd"))
