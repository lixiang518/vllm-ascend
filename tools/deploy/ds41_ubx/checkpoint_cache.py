"""Release checkpoint page cache before and during loading, without changing weights.

Adapted from OTTO's release-checkpoint-page-cache.py and model.drop_page_cache.
Only regular safetensors files within the model directory absent from the FD
snapshot are advised. An inaccessible loader descendant makes a pass skip
reclamation. Other processes may be invisible; the FD snapshot is best effort
and a loader can open a file after the scan.
"""

import argparse
import errno
import json
import os
from pathlib import Path
import stat
import time
import urllib.error
import urllib.request


def read_int(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


class CgroupMemory:
    def __init__(self, groups):
        self.groups = groups

    @classmethod
    def detect(cls, proc_cgroup=Path("/proc/self/cgroup"), mount=Path("/sys/fs/cgroup")):
        try:
            lines = proc_cgroup.read_text().splitlines()
        except OSError:
            return cls([])
        groups = []
        for line in lines:
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            if "memory" in parts[1].split(","):
                root = mount / "memory"
            elif parts[1] == "":
                root = mount
            else:
                continue
            base = root / parts[2].lstrip("/")
            # A cgroup namespace can expose only its root, including rel='/'.
            if not base.is_dir():
                base = root
            while base == root or root in base.parents:
                if base not in groups:
                    groups.append(base)
                if base == root:
                    break
                base = base.parent
        return cls(groups)

    def snapshot(self):
        readings = []
        for group in self.groups:
            usage = read_int(group / "memory.usage_in_bytes")
            if usage is None:
                usage = read_int(group / "memory.current")
            limit = read_int(group / "memory.limit_in_bytes")
            if limit is None:
                limit = read_int(group / "memory.max")
            if usage is not None and limit is not None and 0 < limit < (1 << 62):
                readings.append((usage / limit, group, usage, limit))
        if not readings:
            return {"cgroup": None, "usage": None, "limit": None}
        # Check visible ancestors as well as the leaf: Pod limits can bind first.
        _, group, usage, limit = max(readings, key=lambda reading: reading[0])
        return {"cgroup": str(group), "usage": usage, "limit": limit}


def open_files(proc_root=Path("/proc"), loader_parent_pid=None):
    def loader_process(process):
        if loader_parent_pid is None:
            return False
        seen = set()
        pid = int(process.name)
        while pid and pid not in seen:
            if pid == loader_parent_pid:
                return True
            seen.add(pid)
            try:
                status = (proc_root / str(pid) / "status").read_text()
                pid = int(next(line.split()[1] for line in status.splitlines()
                               if line.startswith("PPid:")))
            except FileNotFoundError:
                return False  # Process exited during the scan.
            except (OSError, ValueError, StopIteration):
                return True  # Unknown ancestry is treated conservatively.
        return False

    held = set()
    unreadable = 0
    unreadable_loaders = 0
    for process in proc_root.iterdir():
        if not process.name.isdigit():
            continue
        try:
            fds = list((process / "fd").iterdir())
        except FileNotFoundError:
            continue  # Process exited during the scan.
        except OSError:
            unreadable += 1
            unreadable_loaders += int(loader_process(process))
            continue
        for fd in fds:
            try:
                info = fd.stat()
                held.add((info.st_dev, info.st_ino))
            except FileNotFoundError:
                continue  # FD closed during the scan.
            except OSError:
                unreadable += 1
                unreadable_loaders += int(loader_process(process))
    return held, unreadable, unreadable_loaders


def reclaim(model_dir, memory, *, ratio=0.80, force=False, sync_files=False,
            proc_root=Path("/proc"), loader_parent_pid=None):
    before = memory.snapshot()
    triggered = force or (before["usage"] is not None and
                          before["usage"] >= before["limit"] * ratio)
    record = {"event": "reclaim", "before": before, "triggered": triggered,
              "advised_files": 0, "advised_bytes": 0, "skipped_open": 0,
              "errors": 0}
    if not triggered:
        return record
    held, unreadable, unreadable_loaders = open_files(proc_root, loader_parent_pid)
    record["unreadable_fds"] = unreadable
    record["unreadable_loader_fds"] = unreadable_loaders
    if unreadable_loaders:
        record["skip_reason"] = "incomplete_loader_fd_scan"
        return record
    root = model_dir.resolve()
    for path in sorted(root.glob("*.safetensors")):
        if not path.resolve().is_relative_to(root):
            continue
        fd = None
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                continue
            if (info.st_dev, info.st_ino) in held:
                record["skipped_open"] += 1
                continue
            if sync_files:
                # Downloaded dirty pages must be written before DONTNEED works.
                try:
                    os.fdatasync(fd)
                except OSError as error:
                    if error.errno != errno.EROFS:
                        raise
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            record["advised_files"] += 1
            record["advised_bytes"] += info.st_size
        except OSError as error:
            record["errors"] += 1
            emit({"event": "file_skipped", "file": str(path), "error": str(error)})
        finally:
            if fd is not None:
                os.close(fd)
    # advised_bytes is file size covered by advice, not measured freed memory.
    record["after"] = memory.snapshot()
    return record


def emit(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def health_ready(url, timeout):
    if not url:
        return False
    try:
        # Readiness is local and must not go through an injected HTTP proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--oneshot", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sync-files", action="store_true")
    parser.add_argument("--health-url")
    parser.add_argument("--loader-parent-pid", type=int, default=os.getppid())
    parser.add_argument("--high-water-ratio", type=float, default=0.80)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--max-seconds", type=float, default=14400)
    args = parser.parse_args(argv)
    if not args.model_dir.is_dir():
        parser.error("model directory does not exist")
    if not 0 < args.high_water_ratio <= 1:
        parser.error("high-water-ratio must be in (0, 1]")
    if not 0 < args.interval < float("inf") or not 0 < args.max_seconds < float("inf"):
        parser.error("interval and max-seconds must be finite positive numbers")
    if not args.oneshot and not args.health_url:
        parser.error("loading mode requires health-url")
    memory = CgroupMemory.detect()
    deadline = time.monotonic() + args.max_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            emit({"stop": "max_seconds"})
            return 0
        if not args.oneshot and health_ready(args.health_url, min(3, remaining)):
            emit({"stop": "health_ready"})
            return 0
        if time.monotonic() >= deadline:
            emit({"stop": "max_seconds"})
            return 0
        emit(reclaim(args.model_dir, memory, ratio=args.high_water_ratio,
                     force=args.force, sync_files=args.sync_files,
                     loader_parent_pid=args.loader_parent_pid))
        if args.oneshot:
            return 0
        time.sleep(max(0, min(args.interval, deadline - time.monotonic())))


if __name__ == "__main__":
    raise SystemExit(main())
