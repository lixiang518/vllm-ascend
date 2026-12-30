"""Discover the single D node from Bernard, scoped by PSM, env and role."""
from dataclasses import dataclass
import ipaddress

DECODE_CLUSTER = 'glm53-pd-decode'
PREFILL_CLUSTER = 'glm53-pd-prefill'


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int

    @property
    def url(self):
        host = f'[{self.host}]' if ':' in self.host else self.host
        return f'http://{host}:{self.port}'


def endpoint(host, port):
    address = ipaddress.ip_address(str(host).strip('[]'))
    if address.is_loopback or address.is_unspecified or address.is_link_local or address.is_multicast:
        raise ValueError('D endpoint must be a usable cross-node IP')
    if isinstance(port, bool) or not isinstance(port, (int, str)):
        raise ValueError('Invalid D service discovery port')
    port = int(port)
    if not 1 <= port <= 65535:
        raise ValueError('Invalid D service discovery port')
    return Endpoint(str(address), port)


class DecodeDiscovery:
    def __init__(self, env, lookup=None):
        self.pairing = None
        if env.get('GLM_PD_ROLE') == 'local':
            address = ipaddress.ip_address(env['GLM_LOCAL_DECODE_HOST'])
            port = int(env.get('GLM_D_ENGINE_PORT', '8250'))
            if not address.is_loopback or not 1 <= port <= 65535:
                raise ValueError('Local D endpoint must use loopback and a valid internal port')
            self.static = Endpoint(str(address), port)
            self.psm = self.env = ''
            return
        if env.get('GLM_PD_AUTO') == '1':
            if env.get('GLM_DECODE_HOST') or env.get('GLM_DECODE_PORT'):
                raise ValueError('Automatic pairing supplies D endpoints; remove GLM_DECODE_HOST/GLM_DECODE_PORT')
            from pairing import PairDiscovery
            self.pairing = PairDiscovery(env, lookup)
            self.engine_port = int(env.get('GLM_D_ENGINE_PORT', '8250'))
            if not 1 <= self.engine_port <= 65535:
                raise ValueError('Invalid shared internal D port')
            self.static = None
            self.psm, self.env = self.pairing.psm, self.pairing.env
            return
        host, port = env.get('GLM_DECODE_HOST', '').strip(), env.get('GLM_DECODE_PORT', '').strip()
        if bool(host) != bool(port):
            raise ValueError('GLM_DECODE_HOST and GLM_DECODE_PORT must be supplied together, or both omitted for automatic discovery')
        self.static = endpoint(host, port) if host else None
        self.psm = (env.get('GLM_DECODE_PSM') or env.get('PSM') or '').strip()
        platform_env = env.get('BERNARD_SD_ENV', '').strip()
        self.env = (env.get('GLM_SD_ENV') or platform_env).strip()
        if not self.static:
            if not self.psm or not self.env:
                raise ValueError('Automatic D discovery requires platform PSM and BERNARD_SD_ENV (or GLM_DECODE_PSM and GLM_SD_ENV)')
            if platform_env and self.env != platform_env:
                raise ValueError('GLM_SD_ENV must match platform BERNARD_SD_ENV')
        self.lookup = lookup

    def resolve(self):
        if self.pairing is not None:
            peer = self.pairing.peer('prefill')
            return endpoint(peer.host, self.engine_port) if peer is not None else None
        if self.static:
            return self.static
        if self.lookup is None:
            import servicediscovery
            self.lookup = servicediscovery.lookup
        pods = self.lookup(self.psm, address_family='dual-stack', cachetime=0, timeout=3)
        if not isinstance(pods, (list, tuple)):
            raise ValueError('Unexpected service discovery response type')
        candidates = set()
        for pod in pods:
            if not isinstance(pod, dict):
                raise ValueError('Malformed service discovery pod')
            tags = pod.get('Tags')
            if not isinstance(tags, dict):
                continue
            if tags.get('cluster') != DECODE_CLUSTER or tags.get('env') != self.env or tags.get('kind') != 'pod':
                continue
            if 'Host' not in pod or 'Port' not in pod:
                raise ValueError('D service discovery record has no Host/Port')
            candidates.add(endpoint(pod['Host'], pod['Port']))
        if len(candidates) > 1:
            raise ValueError('More than one D endpoint matches PSM/env/role; two-node deployment requires exactly one D')
        return next(iter(candidates), None)
