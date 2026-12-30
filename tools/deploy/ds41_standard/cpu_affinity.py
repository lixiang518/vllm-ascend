import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
if len(sys.argv)!=6 or sys.argv[1] not in ("apply","restore","check"):
    raise SystemExit("cpu_affinity.py apply|restore|check launcher_pid P0_pid P1_pid D_pid")
leader,*apis = map(int,sys.argv[2:])
if str(root / "launch.py") not in Path(f"/proc/{leader}/cmdline").read_text().split("\0"):
    raise RuntimeError("Unexpected launcher")
for api in apis:
    stat=Path(f"/proc/{api}/stat").read_text().split()
    if int(stat[3])!=leader or int(stat[4])!=api:
        raise RuntimeError("Unexpected API process group")
path=Path(os.environ["PD_RUNTIME_DIR"]) / f"affinity-{leader}.json"

def info(tid):
    f = Path(f"/proc/{tid}/stat").read_text().split()
    return (int(f[4]), f[21])


if sys.argv[1] == "restore":
    for tid, (birth, mask) in json.loads(path.read_text()).items():
        try:
            if info(tid)[0] in apis and info(tid)[1] == birth:
                os.sched_setaffinity(int(tid), set(mask))
        except (ProcessLookupError, FileNotFoundError):
            pass
    print("Restored")
    sys.exit()
g = {}
for p in sorted(Path("/proc").glob("[0-9]*")):
    try:
        f = (p / "stat").read_text().split()
        if int(f[4]) in apis and f[1].startswith("(VLLM::Worker_"):
            g.setdefault(int(f[3]), []).append(int(f[0]))
    except FileNotFoundError:
        pass
if sorted(map(len, g.values())) != [4, 4, 8]:
    raise RuntimeError("Expected two PCP4 groups and one TP8 group")
plan = {}
old = {}
np = 0
for core, workers in sorted(g.items(),key=lambda item:apis.index(info(item[0])[0])):
    d = len(workers) == 8
    base = 68 if d else 4 + np * 25
    if not d:
        np += 1
    for i, pid in enumerate(workers + [core]):
        lo = base + i * 5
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
                elif busy == t:
                    mask = {lo + 2}
                else:
                    mask = aux
                group, birth = info(tid)
                assert group in apis
                orig = os.sched_getaffinity(tid)
                if len(orig) < 100:
                    continue
                old[tid] = [birth, sorted(orig)]
                plan[tid] = mask
            except (FileNotFoundError, ProcessLookupError):
                pass
if any(not mask.issubset(old[tid][1]) for tid, mask in plan.items()):
    raise RuntimeError("Incompatible CPU topology")
if not plan or any(Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read_text().strip() != f"{i},{i+128}" for i in range(4,113)):
    raise RuntimeError("Unexpected SMT layout or empty affinity plan")
if sys.argv[1] == "check":
    print("Dry run",len(plan),g)
    sys.exit()
if not path.exists():
    path.write_text(json.dumps(old))
for tid, mask in plan.items():
    try:
        if info(tid)[0] in apis and info(tid)[1] == old[tid][0]:
            os.sched_setaffinity(tid, mask)
    except (FileNotFoundError, ProcessLookupError):
        pass
print("Applied", len(plan), g)
