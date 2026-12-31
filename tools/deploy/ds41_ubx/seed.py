import json
import shutil
import sys
from pathlib import Path

base_root = Path('/opt/tiger/merlin-pd/runtime')
seed_base = Path('/opt/tiger/merlin-pd/static_kernel_seed')
cutoff = sys.argv[1] if len(sys.argv) > 1 else ''

candidates = []
for d in sorted(base_root.iterdir()):
    cache = d / 'static_kernel_compile_outputs' / 'static_kernel_cache'
    if cache.is_dir() and list(cache.glob('*.json')):
        candidates.append(d)
if len(candidates) != 1:
    raise SystemExit(f'expected exactly one runtime port with static kernel cache, got {[c.name for c in candidates]}')
port_dir = candidates[0]
base = port_dir / 'static_kernel_compile_outputs'
cache_files = sorted((base / 'static_kernel_cache').glob('*.json'))
if not cache_files:
    raise SystemExit('no static kernel cache json found')
src_json = cache_files[0]
data = json.loads(src_json.read_text())

def entry_ts(value: str) -> str:
    name = Path(value).parent.name
    if name.startswith('ts'):
        return name[2:16]
    return name[:14]

fresh = {}
for key, value in data.items():
    ts = entry_ts(value)
    if (not cutoff or ts >= cutoff) and Path(value).is_file():
        fresh[key] = value
print('runtime port', port_dir.name, 'total entries', len(data), 'fresh entries', len(fresh), 'cutoff', cutoff or '-')
if not fresh:
    raise SystemExit('no fresh entries found')

if seed_base.exists():
    raise SystemExit("existing seed retained")
seed_cache = seed_base / 'static_kernel_cache'
seed_cache.mkdir(parents=True, exist_ok=True)
(seed_cache / src_json.name).write_text(json.dumps(fresh, indent=1))
dirs = sorted({Path(v).parent.name for v in fresh.values()})
total = 0
for dirname in dirs:
    src = base / dirname
    dst = seed_base / dirname
    shutil.copytree(src, dst)
    total += sum(p.stat().st_size for p in dst.rglob('*') if p.is_file())
(seed_base / 'SEED_INFO.txt').write_text(
    f'port={port_dir.name} entries={len(fresh)} dirs={len(dirs)} cutoff={cutoff}\n')
print('seed dirs', len(dirs), 'bytes', total)
for dirname in dirs:
    print(' ', dirname)
