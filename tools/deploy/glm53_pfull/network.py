"""Discover local worker/management IPs and active host RoCE like PCIe PD."""
import ipaddress
import json
from pathlib import Path
import subprocess


def usable(value):
    try:
        address = ipaddress.ip_address(value.strip('[]'))
    except (ValueError, AttributeError):
        return False
    return not (address.is_loopback or address.is_link_local or address.is_unspecified or address.is_multicast)


def local_addresses():
    output = subprocess.run(['ip', '-j', 'address', 'show'], capture_output=True, text=True, check=True)
    result = {}
    for interface in json.loads(output.stdout):
        addresses = [entry['local'] for entry in interface.get('addr_info', [])
                     if entry.get('family') in ('inet', 'inet6') and usable(entry.get('local'))]
        if addresses:
            result[interface['ifname']] = addresses
    return result


def first_address(addresses, family=4):
    return next((value for value in addresses if ipaddress.ip_address(value).version == family), None)


def active_roce_addresses(interfaces, root=Path('/sys/class/infiniband')):
    result = []
    for netdev in sorted(root.glob('*/ports/*/gid_attrs/ndevs/*')):
        port = netdev.parents[2]
        try:
            interface = netdev.read_text().strip()
            gid_type = (port / 'gid_attrs' / 'types' / netdev.name).read_text().strip()
            gid = ipaddress.IPv6Address((port / 'gids' / netdev.name).read_text().strip())
            state = (port / 'state').read_text().split(':', 1)[-1].strip()
        except (OSError, ValueError):
            continue
        address = str(gid.ipv4_mapped or gid)
        if gid_type == 'RoCE v2' and state == 'ACTIVE' and address in interfaces.get(interface, []):
            result.append((interface, address))
    return result


def resolve_network(env, addresses=None, roce=None):
    env = dict(env)
    addresses = local_addresses() if addresses is None else addresses
    requested_interface = env.get('GLM_NETWORK_INTERFACE') or env.get('PD_NETWORK_INTERFACE')
    preferred_interface = requested_interface or 'eth1'
    override = env.get('GLM_NODE_IP') or env.get('PD_WORKER_IP')
    worker_ip = override or first_address(addresses.get(preferred_interface, []))
    if not worker_ip:
        for key in ('BYTED_HOST_IP', 'BYTED_HOST_IPV6', 'MY_HOST_IPV6'):
            candidate = env.get(key, '').strip('[]')
            if usable(candidate) and any(candidate in values for values in addresses.values()):
                worker_ip = candidate
                break
    if not worker_ip and not requested_interface:
        for interface in ['eth0', *addresses]:
            values = addresses.get(interface, [])
            worker_ip = first_address(values) or first_address(values, 6)
            if worker_ip:
                break
    if not worker_ip or not usable(worker_ip):
        raise ValueError('No usable local worker IP; check the container network or GLM_NETWORK_INTERFACE')
    worker_ip = worker_ip.strip('[]')
    worker_interface = next((name for name, values in addresses.items() if worker_ip in values), None)
    if worker_interface is None or (requested_interface and worker_interface != requested_interface):
        raise ValueError(f'Worker IP {worker_ip} is not assigned to the selected local interface')
    management_interface = env.get('GLM_MANAGEMENT_INTERFACE') or env.get('PD_MANAGEMENT_INTERFACE') or 'eth0'
    management_ip = env.get('GLM_MANAGEMENT_IP') or first_address(addresses.get(management_interface, []))
    if not management_ip:
        management_interface, management_ip = worker_interface, worker_ip
    if management_ip not in addresses.get(management_interface, []):
        raise ValueError('Management IP is not assigned to the selected local interface')
    env.update(GLM_NODE_IP=worker_ip, GLM_NETWORK_INTERFACE=worker_interface,
               GLM_MANAGEMENT_IP=management_ip, GLM_MANAGEMENT_INTERFACE=management_interface,
               GLM_LOCAL_IPS=json.dumps(sorted({value for values in addresses.values() for value in values})))
    env.setdefault('GLM_BIND_HOST', '::' if env.get('BYTED_HOST_IPV6') or ':' in worker_ip else '0.0.0.0')
    if not env.get('GLM_RDMA_IP'):
        roce = active_roce_addresses(addresses) if roce is None else roce
        preferred = env.get('GLM_RDMA_INTERFACE') or env.get('PD_HOST_ROCE_INTERFACE') or worker_interface
        selected = next((address for interface, address in roce if interface == preferred), None)
        if selected:
            env['GLM_RDMA_IP'] = selected
        # Otherwise let the official A5 driver/Ascend transport discover its
        # native topology; never pretend the management IP is a host RoCE IP.
    return env
