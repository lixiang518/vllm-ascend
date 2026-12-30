"""Assign one P and one D from exactly two pods in a shared Bernard group."""
import ipaddress
import json
import time

from discovery import endpoint


class PairDiscovery:
    def __init__(self, env, lookup=None):
        self.psm = (env.get('GLM_DECODE_PSM') or env.get('PSM') or '').strip()
        self.group = env.get('GLM_PD_GROUP', 'glm53-pd').strip()
        platform_env = env.get('BERNARD_SD_ENV', '').strip()
        self.env = (env.get('GLM_SD_ENV') or platform_env).strip()
        if not self.psm or not self.group or not self.env:
            raise ValueError('Automatic pairing requires PSM, BERNARD_SD_ENV and a nonempty GLM_PD_GROUP')
        if platform_env and self.env != platform_env:
            raise ValueError('GLM_SD_ENV must match platform BERNARD_SD_ENV')
        self.local_hosts = set(json.loads(env.get('GLM_LOCAL_IPS', '[]')))
        self.local_hosts.update(env[key].strip('[]') for key in ('GLM_NODE_IP', 'GLM_MANAGEMENT_IP', 'GLM_SD_LOCAL_HOST') if env.get(key))
        preferred = env.get('GLM_SD_LOCAL_HOST') or env.get('BYTED_HOST_IPV6') or env.get('BYTED_HOST_IP') or env.get('GLM_NODE_IP')
        self.family = ipaddress.ip_address(preferred.strip('[]')).version
        self.port = int(env.get('GLM_SD_LOCAL_PORT') or env.get('PORT0', '8000'))
        if not 1 <= self.port <= 65535:
            raise ValueError('Invalid local Bernard service port')
        self.lookup = lookup

    def resolve(self):
        if self.lookup is None:
            import servicediscovery
            self.lookup = servicediscovery.lookup
        records = self.lookup(self.psm, address_family='dual-stack', cachetime=0, timeout=3)
        if not isinstance(records, (list, tuple)):
            raise ValueError('Unexpected service discovery response type')
        members = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError('Malformed service discovery pod')
            tags = record.get('Tags')
            if not isinstance(tags, dict) or tags.get('cluster') != self.group or tags.get('env') != self.env or tags.get('kind') != 'pod':
                continue
            if 'Host' not in record or 'Port' not in record:
                raise ValueError('Pairing record has no Host/Port')
            member = endpoint(record['Host'], record['Port'])
            if ipaddress.ip_address(member.host).version == self.family:
                members.add(member)
        if len(members) > 2:
            raise ValueError('Automatic GLM pairing requires exactly two pods; use a distinct GLM_PD_GROUP for this reservation')
        if len(members) < 2:
            return None
        pair = tuple(sorted(members, key=lambda member: (ipaddress.ip_address(member.host).packed, member.port)))
        if pair[0].host == pair[1].host:
            raise ValueError('Automatic GLM pairing requires two different hosts with 8 NPUs each')
        local = [member for member in pair if member.host in self.local_hosts and member.port == self.port]
        if len(local) != 1:
            raise ValueError('The local pod is not uniquely present in the selected GLM group')
        return pair

    def peer(self, local_role):
        pair = self.resolve()
        if pair is None:
            return None
        local_index = 0 if local_role == 'prefill' else 1
        member = pair[local_index]
        if member.host not in self.local_hosts or member.port != self.port:
            raise ValueError('GLM group ordering changed; restart both nodes of this reservation together')
        return pair[1 - local_index]


def assign(env, pair):
    source = PairDiscovery(env)
    local_index = next((index for index, member in enumerate(pair) if member.host in source.local_hosts and member.port == source.port), None)
    if local_index is None:
        raise ValueError('Local pod missing from GLM pairing')
    local = pair[local_index]
    result = dict(env, GLM_PD_AUTO='1', GLM_PD_ROLE='prefill' if local_index == 0 else 'decode',
                  GLM_SD_LOCAL_HOST=local.host, GLM_SD_LOCAL_PORT=str(local.port),
                  GLM_PD_PAIR=json.dumps([{'host': member.host, 'port': member.port} for member in pair]))
    return result


def wait_for_pair(env, lookup=None, sleep=time.sleep, clock=time.monotonic):
    source = PairDiscovery(env, lookup)
    timeout = float(env.get('GLM_PAIR_TIMEOUT', '900'))
    if not 0 < timeout < float('inf'):
        raise ValueError('GLM_PAIR_TIMEOUT must be a finite positive number')
    deadline = clock() + timeout
    last_error = 'Waiting for both reserved nodes to register in Bernard'
    while clock() < deadline:
        try:
            pair = source.resolve()
        except ValueError:
            raise
        except Exception as error:
            last_error = str(error)
        else:
            if pair is not None:
                return assign(env, pair)
        print(f'[glm53] pairing group={source.group}: {last_error}', flush=True)
        sleep(min(5, max(0, deadline - clock())))
    raise TimeoutError(f'GLM pairing timed out: {last_error}; check common Bernard tags and visibility of both pods before engine readiness')
