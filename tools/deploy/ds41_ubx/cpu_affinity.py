import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
if len(sys.argv) != 6 or sys.argv[1] not in ("apply", "restore", "check"):
    raise SystemExit("cpu_affinity.py apply|restore|check launcher_pid P0_pid P1_pid D_pid")
action = sys.argv[1]
leader, *apis = map(int, sys.argv[2:])
if str(root / "launch.py") not in Path(f"/proc/{leader}/cmdline").read_text().split("\0"):
    raise RuntimeError("Unexpected launcher")
for api in apis:
    stat = Path(f"/proc/{api}/stat").read_text().split()
    if int(stat[3]) != leader:
        raise RuntimeError("Unexpected API process parent")
path = Path(os.environ.get("PD_RUNTIME_DIR", str(root / "runtime"))) / f"affinity-{leader}.json"

if action == "restore":
    for tid, (birth, mask) in json.loads(path.read_text()).items():
        try:
            stat = Path(f"/proc/{tid}/stat").read_text().split()
            if stat[21] == birth:
                os.sched_setaffinity(int(tid), set(mask))
        except (ProcessLookupError, FileNotFoundError):
            pass
    print("Restored")
    sys.exit()

procs = {}
for p in sorted(Path("/proc").glob("[0-9]*")):
    try:
        f = (p / "stat").read_text().split()
        procs[int(p.name)] = {"comm": f[1], "ppid": int(f[3]), "start": f[21]}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass

api_set = set(apis)
groups = {}
for pid, info in procs.items():
    if not info["comm"].startswith("(VLLM::Worker_"):
        continue
    core = procs.get(info["ppid"])
    if core is None or core["ppid"] not in api_set:
        continue
    groups.setdefault(core["ppid"], {"core": info["ppid"], "workers": []})["workers"].append(pid)

counts = [len(groups.get(api, {}).get("workers", [])) for api in apis]
if counts != [4, 4, 8]:
    raise RuntimeError(f"Expected two PCP4 groups and one TP8 group, got {counts}")

bases = (4, 29, 68)
plan = {}
old = {}
for group_index, api in enumerate(apis):
    group = groups[api]
    base = bases[group_index]
    for index, pid in enumerate(sorted(group["workers"]) + [group["core"]]):
        lo = base + index * 5
        aux = set(range(lo + 3, lo + 5)) | set(range(lo + 128, lo + 133))
        tasks = sorted(Path(f"/proc/{pid}/task").iterdir())
        hot = [t for t in tasks if t.name != str(pid) and (t / "comm").read_text().startswith("VLLM::Worker")]
        busy = max(hot, key=lambda t: int((t / "stat").read_text().split()[13])) if hot else None
        for t in tasks:
            tid = int(t.name)
            try:
                name = (t / "comm").read_text()
                if tid == pid:
                    mask = {lo}
                elif name.startswith("RT_RECYCLE"):
                    mask = {lo + 1}
                elif busy is not None and t == busy:
                    mask = {lo + 2}
                else:
                    mask = aux
                orig = os.sched_getaffinity(tid)
                if len(orig) < 100:
                    continue
                start = (t / "stat").read_text().split()[21]
                old[tid] = [start, sorted(orig)]
                plan[tid] = mask
            except (FileNotFoundError, ProcessLookupError):
                pass

if not plan:
    raise RuntimeError("Empty affinity plan")
if any(not mask.issubset(old[tid][1]) for tid, mask in plan.items()):
    raise RuntimeError("Incompatible CPU topology")
for i in range(4, 113):
    siblings = Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read_text().strip()
    if siblings != f"{i},{i + 128}":
        raise RuntimeError("Unexpected SMT layout")
if action == "check":
    print("Dry run", len(plan), counts)
    sys.exit()
if not path.exists():
    path.write_text(json.dumps(old))
for tid, mask in plan.items():
    try:
        if Path(f"/proc/{tid}/stat").read_text().split()[21] == old[tid][0]:
            os.sched_setaffinity(tid, mask)
    except (FileNotFoundError, ProcessLookupError):
        pass
print("Applied", len(plan), counts)
