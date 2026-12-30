"""Install and seed the optional 950PR startup cache profile."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

LOG = logging.getLogger("merlin-pd")
RUNTIME = Path("/opt/tiger/vllm/runtime")
APP = RUNTIME.parent
STATIC = Path("static_kernel_compile_outputs")
INDEX = Path("static_kernel_cache/CANN-9.2.1_Ascend950PR_9579.json")
STATIC_SEED = Path("static_kernel_seed") / STATIC
TRITON_SEED = Path("startup_seed")
STATIC_MARKER = "@pd-static-cache"
TRITON_MARKER = "@pd-triton-cache"
BUCKETS = [8, 16, 24, 32, 40, 48, 56, 64]
BLOCKS = "96000"
MODEL_SOURCE = os.environ.get(
    "PD_STARTUP_CACHE_MODEL_SOURCE",
    "hdfs://<cluster>/<path>/models/deepseek-ai/DeepSeek-V4.1-Flash-1214",
)
SEED_DIRS = ("static_kernel_seed", "startup_seed", "cannbotdsl_cache")


def flag_value(args, name):
    matches = [(i, arg) for i, arg in enumerate(args) if arg.partition("=")[0] == name]
    if not matches:
        return None, None
    if len(matches) != 1:
        raise ValueError(f"Duplicate {name}")
    i, arg = matches[0]
    if "=" in arg:
        return slice(i, i + 1), arg.split("=", 1)[1]
    if i + 1 == len(args) or args[i + 1].startswith("--"):
        raise ValueError(f"Missing {name} value")
    return slice(i, i + 2), args[i + 1]


def decode_args(args, env):
    profile = env.get("PD_STARTUP_CACHE_PROFILE") == "1"
    args = list(args)
    block_flag = "--num-gpu-blocks-override"
    _, blocks = flag_value(args, block_flag)
    default_blocks = env.get("PD_NUM_GPU_BLOCKS_OVERRIDE", BLOCKS)
    if profile and (default_blocks != BLOCKS or blocks not in (None, BLOCKS)):
        raise ValueError(f"Startup cache profile requires {block_flag} and PD_NUM_GPU_BLOCKS_OVERRIDE={BLOCKS}")
    if blocks is None:
        args.extend([block_flag, default_blocks])

    if not profile and env.get("PD_DECODE_FAST_GRAPH", "1") != "1":
        return args
    span, raw = flag_value(args, "--compilation-config")
    config = json.loads(raw or "{}")
    flags = {arg.partition("=")[0] for arg in args}
    if "--enforce-eager" in flags or config.get("mode") != 3 or config.get("cudagraph_mode") != "FULL_DECODE_ONLY":
        if profile:
            raise ValueError("Startup cache profile requires mode=3 and FULL_DECODE_ONLY without --enforce-eager")
        return args
    if profile:
        _, raw = flag_value(args, "--additional-config")
        additional = json.loads(raw or "{}")
        ascend = additional.get("ascend_compilation_config", {})
        if (ascend.get("enable_static_kernel") is not True or ascend.get("enable_npugraph_ex") is not True
                or additional.get("disable_static_kernel_compile_cache")
                or ascend.get("disable_static_kernel_compile_cache")):
            raise ValueError("Startup cache profile requires Ascend static kernel support")
    if flags & {"--cudagraph-capture-sizes", "--max-cudagraph-capture-size"}:
        raise ValueError("Configure Decode graph buckets only in --compilation-config")
    if any(("cudagraph_capture" in key or key == "max_prefill_cudagraph_capture_tokens") and key not in
           {"cudagraph_capture_sizes", "max_cudagraph_capture_size"} for key in config):
        raise ValueError("Fast Decode graph cannot be combined with other graph bucket settings")
    config.update(cudagraph_capture_sizes=BUCKETS, max_cudagraph_capture_size=BUCKETS[-1])
    args[span] = ["--compilation-config", json.dumps(config, separators=(",", ":"))]
    return args


def relocate_index(path, source, target, artifacts, *, required=False):
    """Rewrite path values only, preserving the compiler's cache lookup keys."""
    payload = json.loads(path.read_text())
    source, target = str(source), str(target)
    count = 0

    def relocate(value):
        nonlocal count
        if isinstance(value, dict):
            return {key: relocate(child) for key, child in value.items()}
        if isinstance(value, list):
            return [relocate(child) for child in value]
        if isinstance(value, str) and (value == source or value.startswith(source + "/")):
            suffix = value[len(source):]
            relative = Path(suffix.lstrip("/"))
            if ".." in relative.parts or not (artifacts / relative).exists():
                raise ValueError(f"Cache index references a missing or invalid artifact: {value}")
            count += 1
            return target + suffix
        return value

    updated = relocate(payload)
    if required and not count:
        raise ValueError(f"No relocatable artifact paths in {path}")
    return updated, count


def rewrite_index(path, source, target, artifacts, *, required=False):
    updated, count = relocate_index(path, source, target, artifacts, required=required)
    if count:
        path.write_text(json.dumps(updated, separators=(",", ":")) + "\n")


def triton_entries(path):
    return [entry for entry in sorted(path.iterdir()) if entry.name != "lock" and entry.is_dir()]


def triton_group(path, target, *, producer_runtime=None):
    data = json.loads(path.read_text())
    children = data.get("child_paths")
    if not isinstance(children, dict) or not children:
        raise ValueError(f"Invalid Triton group: {path}")
    for key, value in children.items():
        entry = Path(value)
        if producer_runtime is None:
            relative = entry.relative_to(TRITON_MARKER)
            valid = len(relative.parts) == 1
        else:
            relative = entry.relative_to(producer_runtime)
            # A Prefill may carry an entire group copied from the other port.
            valid = (len(relative.parts) == 4 and relative.parts[0].isascii()
                     and relative.parts[0].isdigit() and relative.parts[1:3] == ("triton", path.parent.name))
        artifact = path.parent / entry.name
        if not valid or entry.name in ("", "..") or not artifact.is_file():
            raise ValueError(f"Triton group references a missing or invalid artifact: {path}: {value}")
        children[key] = str(Path(target) / entry.name)
    return data


def rewrite_triton_group(path, target, *, producer_runtime=None):
    data = triton_group(path, target, producer_runtime=producer_runtime)
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def validate_seed_tree(root):
    static = root / STATIC_SEED
    index, _ = relocate_index(static / INDEX, STATIC_MARKER, STATIC_MARKER, static, required=True)
    if not isinstance(index, dict) or len(index) != 9:
        raise ValueError("Expected 9 entries in the CANN 9.2.1 / Ascend950PR_9579 index")
    if not any(path.is_file() and path.stat().st_size for path in static.rglob("*.run")):
        raise ValueError("Static cache archive is missing compiled .run files")
    for role in ("decode", "prefill"):
        entries = triton_entries(root / TRITON_SEED / role / "triton")
        if not entries:
            raise ValueError(f"Missing Triton seed entries for {role}")
        for entry in entries:
            if not any(path.is_file() and path.stat().st_size for path in entry.rglob("*")):
                raise ValueError(f"Empty Triton seed entry: {entry}")
            for group in entry.glob("__grp__*.json"):
                triton_group(group, TRITON_MARKER)
    objects = list((root / "cannbotdsl_cache").rglob("*.so"))
    if len(objects) != 12 or any(not p.is_file() or not p.stat().st_size for p in objects):
        raise ValueError("Expected 12 CANNBOTDSL shared objects")


def install_bundle(archive, expected_hash, app):
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_hash:
            raise ValueError(f"Startup cache archive checksum mismatch: {digest}")
        stream.seek(0)
        with tempfile.TemporaryDirectory(dir=app) as staging, tarfile.open(fileobj=stream, mode="r:gz") as bundle:
            for member in bundle:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unexpected startup cache archive member: {member.name}")
                bundle.extract(member, staging, filter="data")
            root = Path(staging)
            validate_seed_tree(root)
            for name in SEED_DIRS:
                (root / name).rename(app / name)


def copy_cache(source, target):
    # Do not follow symlinks in compiler outputs or producer cache directories.
    if source.is_symlink() or any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError(f"Unexpected symlink in startup cache: {source}")
    shutil.copytree(source, target)


def prepare_bundle(app, runtime, seed, decode_port, prefill_ports, producer_runtime):
    if decode_port is None:
        candidates = [int(path.name) for path in runtime.iterdir()
                      if path.name.isascii() and path.name.isdigit() and (path / STATIC / INDEX).is_file()]
        if len(candidates) != 1:
            raise ValueError("Cannot identify a unique Decode cache directory; pass --decode-port from the startup log")
        decode_port = candidates[0]
    ports = [decode_port, *prefill_ports]
    if len(ports) != 3 or len(set(ports)) != 3 or any(type(p) is not int or not 1 <= p <= 65535 for p in ports):
        raise ValueError("Supply one Decode port and both distinct Prefill ports from the startup log")
    source = runtime / str(decode_port) / STATIC
    static = seed / STATIC_SEED
    copy_cache(source, static)
    rewrite_index(static / INDEX, producer_runtime / str(decode_port) / STATIC, STATIC_MARKER, static, required=True)
    for role, role_ports in (("decode", [decode_port]), ("prefill", prefill_ports)):
        target = seed / TRITON_SEED / role / "triton"
        target.mkdir(parents=True)
        for port in role_ports:
            entries = triton_entries(runtime / str(port) / "triton")
            if not entries:
                raise ValueError(f"Missing Triton cache entries for {role} port {port}")
            for entry in entries:
                copied = target / entry.name
                # Keep each cache key as one complete group, even on a P0/P1 hit.
                if copied.exists():
                    continue
                copy_cache(entry, copied)
                for group in copied.glob("__grp__*.json"):
                    rewrite_triton_group(group, TRITON_MARKER, producer_runtime=producer_runtime)
    copy_cache(app / "cannbotdsl_cache", seed / "cannbotdsl_cache")


def export_bundle(app, archive, *, prepared=False, runtime=None, decode_port=None, prefill_ports=(),
                  producer_runtime=None):

    def regular_only(member):
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"Unexpected startup cache archive member: {member.name}")
        return member

    with tempfile.TemporaryDirectory(dir=archive.parent) as staging:
        output = Path(staging) / archive.name
        seed = app if prepared else Path(staging) / "seed"
        if not prepared:
            runtime = (runtime or app / "runtime").resolve()
            prepare_bundle(app, runtime, seed, decode_port, prefill_ports, producer_runtime or runtime)
        validate_seed_tree(seed)
        with tarfile.open(output, "w:gz") as bundle:
            for name in SEED_DIRS:
                bundle.add(seed / name, arcname=name, filter=regular_only)
        with output.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        os.link(output, archive)
    return digest


def seed_role(app, runtime, role, *, require_seeds=False):
    runtime = runtime.resolve()
    runtime.mkdir(parents=True, exist_ok=True)

    def available(source):
        if source.is_dir():
            return True
        if require_seeds:
            raise ValueError(f"Missing startup cache seed: {source}")
        return False

    source, target = app / TRITON_SEED / role / "triton", runtime / "triton"
    if available(source):
        target.mkdir(exist_ok=True)
        added = 0
        for entry in triton_entries(source):
            destination = target / entry.name
            if destination.exists():
                continue
            with tempfile.TemporaryDirectory(dir=target, prefix=".startup-cache-") as staging:
                copy = Path(staging) / "entry"
                shutil.copytree(entry, copy)
                for group in copy.glob("__grp__*.json"):
                    rewrite_triton_group(group, destination)
                copy.rename(destination)
            added += 1
        LOG.info("Seeded runtime triton cache: %d new entries for %s to port %s",
                 added, role, runtime.name)

    source, target = app / STATIC_SEED, runtime / STATIC
    if role == "decode" and available(source):
        destination = target / INDEX
        payload, _ = relocate_index(source / INDEX, STATIC_MARKER, target, source, required=True)
        existing = json.loads(destination.read_text()) if destination.exists() else {}
        if not isinstance(existing, dict):
            raise ValueError(f"Invalid static kernel cache index: {destination}")
        additions = {key: value for key, value in payload.items() if key not in existing}
        # Copy missing artifacts before publishing keys that refer to them.
        # Keep artifacts and index entries already produced in this runtime.
        for artifact in sorted(source.rglob("*")):
            relative = artifact.relative_to(source)
            if relative == INDEX:
                continue
            path = target / relative
            if artifact.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            elif not path.exists():
                with tempfile.TemporaryDirectory(dir=path.parent, prefix=".startup-cache-") as staging:
                    copy = Path(staging) / "artifact"
                    shutil.copy2(artifact, copy)
                    copy.rename(path)
        if additions:
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".startup-cache-") as staging:
                index = Path(staging) / INDEX.name
                index.write_text(json.dumps(existing | additions, separators=(",", ":")) + "\n")
                index.replace(destination)
        LOG.info("Seeded static kernel cache: %d new entries from %s to port %s",
                 len(additions), source, runtime.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["export"]:
        parser.add_argument("archive", type=Path)
        parser.add_argument("--app", type=Path, default=APP)
        parser.add_argument("--prepared", action="store_true", help="Export the existing seed trees instead of runtime")
        parser.add_argument("--runtime", type=Path, help="Producer runtime root (default: APP/runtime)")
        parser.add_argument("--producer-runtime", type=Path, help="Original absolute runtime path when exporting a local copy")
        parser.add_argument("--decode-port", type=int, help="Decode worker port (default: infer from the static index)")
        parser.add_argument("--prefill-port", type=int, action="append", default=[])
        options = parser.parse_args(sys.argv[2:])
        digest = export_bundle(options.app, options.archive, prepared=options.prepared, runtime=options.runtime,
                               decode_port=options.decode_port, prefill_ports=options.prefill_port,
                               producer_runtime=options.producer_runtime)
        print(f"{digest}  {options.archive}")
    else:
        parser.add_argument("archive", type=Path)
        parser.add_argument("sha256")
        parser.add_argument("--app", type=Path, default=APP)
        options = parser.parse_args()
        install_bundle(options.archive, options.sha256, options.app)
