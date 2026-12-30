"""GLM decode only. Register before vllm_ascend imports its static kernel module."""
import importlib.machinery
import sys

NAME = 'vllm_ascend.compilation.static_kernel'

def apply(module):
    if 'ScatterPaCache' not in module.STATIC_KERNEL_BLACKLIST:
        module.STATIC_KERNEL_BLACKLIST = (*module.STATIC_KERNEL_BLACKLIST, 'ScatterPaCache')
    print('[glm-fast] ScatterPaCache uses regular kernels', file=sys.stderr, flush=True)

class Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        apply(module)

class Hook:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname != NAME:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            spec.loader = Loader(fullname, spec.origin)
            return spec
        print('[glm-fast] unknown loader, keeping original kernel policy', file=sys.stderr)
        return None

if NAME in sys.modules:
    apply(sys.modules[NAME])
else:
    sys.meta_path.insert(0, Hook)
