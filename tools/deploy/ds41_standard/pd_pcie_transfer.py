"""Single-host P->D KV via CANN IPC. Only control descriptors use AF_UNIX.

Each producer owns private P2P HBM slots. D pulls a complete slot into local
HBM and acknowledges only after synchronous D2D completes. No host staging or failover.
"""
import ctypes as c
import logging
import os
from pathlib import Path
import queue
import socket
import struct
import threading

import numpy as np
import torch
import torch_npu  # noqa: F401
from relay_pack import _pack_kv

LOG = logging.getLogger(__name__)
MAX_BYTES = 64 << 20
MAX_SPANS = 4096
HELLO = struct.Struct('!4siI')
SPAN = struct.Struct('!QQ')
PEER = struct.Struct('3i')
KEY_SIZE = 128
TIMEOUT = 30
D2D = 3
HUGE_FIRST_P2P = 3
ENABLE_PEER = 1


def checked(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} failed: {rc}")


def acl_api():
    lib = c.CDLL("libascendcl.so")
    v, i, z, k, u = c.c_void_p, c.c_int32, c.c_size_t, c.c_char_p, c.c_uint64
    for name, types in {
        "aclrtMalloc": [c.POINTER(v), z, i],
        "aclrtFree": [v],
        "aclrtDeviceGetBareTgid": [c.POINTER(i)],
        "aclrtIpcMemGetExportKey": [v,z,k,z,u],
        "aclrtIpcMemSetImportPid": [k,c.POINTER(i),z],
        "aclrtIpcMemImportByKey": [c.POINTER(v),k,u],
        "aclrtIpcMemClose": [k],
        "aclrtMemcpy": [v,z,v,z,i],
    }.items():
        getattr(lib, name).argtypes = types
    return lib


def recv(sock, count):
    buf = bytearray(count)
    view = memoryview(buf)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise ConnectionError("PCIe peer disconnected")
        view = view[n:]
    return bytes(buf)


def check_peer(sock):
    _, uid, _ = PEER.unpack(sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, PEER.size))
    if uid != os.geteuid():
        raise PermissionError("PCIe peer UID mismatch")


def chunks(local, remote, sizes):
    chunk, used = [], 0
    for dst, src, length in zip(local, remote, sizes, strict=True):
        dst, src, length = int(dst), int(src), int(length)
        if length < 0 or length > 1 << 40:
            raise ValueError("Invalid span size")
        while length:
            n = min(length, MAX_BYTES - used)
            chunk.append((dst, src, n))
            used += n
            dst, src, length = dst + n, src + n, length - n
            if used == MAX_BYTES or len(chunk) == MAX_SPANS:
                yield chunk, used
                chunk, used = [], 0
    if chunk:
        yield chunk, used


class Slot:
    def __init__(self, lib, device, export):
        self.lib = lib
        self.stream = torch.npu.Stream(device=device)
        ptr = c.c_void_p()
        checked(lib.aclrtMalloc, c.byref(ptr), MAX_BYTES, HUGE_FIRST_P2P)
        self.base = ptr.value
        self.key = None
        self.allowed = set()
        if export:
            key = c.create_string_buffer(KEY_SIZE)
            try:
                checked(lib.aclrtIpcMemGetExportKey, ptr, MAX_BYTES, key, KEY_SIZE, 0)
                self.key = key.raw
            except BaseException:
                self.close()
                raise

    def allow(self, pid):
        if pid not in self.allowed:
            checked(self.lib.aclrtIpcMemSetImportPid, self.key, c.byref(c.c_int32(pid)), 1)
            self.allowed.add(pid)

    def move(self, spans, gather):
        # Keep order for overlapping destinations and use exact D2D for tails.
        if not gather:
            ordered = sorted(spans)
            overlap = any(a+n > b for (a,n),(b,_) in zip(ordered,ordered[1:]))
        else:
            overlap = False
        if overlap or len(spans) < 16 or any((a | n) & 31 for a,n in spans):
            pos = self.base
            for addr, n in spans:
                dst, src = (pos, addr) if gather else (addr, pos)
                checked(self.lib.aclrtMemcpy, dst, n, src, n, D2D)
                pos += n
            return
        a = np.asarray(spans, dtype=np.int64)
        desc = np.empty((len(spans), 3), dtype=np.int64)
        desc[:, 2] = a[:, 1]
        desc[:, int(gather)] = self.base + a[:,1].cumsum() - a[:,1]
        desc[:, int(not gather)] = a[:,0]
        with torch.npu.stream(self.stream):
            records = torch.from_numpy(desc).to(self.stream.device)
            _pack_kv[(len(spans),)](records, 8192)
            self.stream.synchronize()

    def close(self):
        if self.key:
            checked(self.lib.aclrtIpcMemClose, self.key)
            self.key = None
        if self.base:
            checked(self.lib.aclrtFree, self.base)
            self.base = None


class PcieTransfer:
    def __init__(self, directory, port, device, producer):
        self.directory = Path(directory)
        self.port, self.device, self.producer = port, device, producer
        self.regions = ()
        self.lib = acl_api()
        torch.npu.set_device(device)
        pid = c.c_int32()
        checked(self.lib.aclrtDeviceGetBareTgid, c.byref(pid))
        self.pid = pid.value
        self.stop = threading.Event()
        self.threads = []
        self.listener = None
        self.logged = False
        self.slots = []
        self.free = queue.Queue()
        self.quarantine = set()
        self.lock = threading.Lock()
        self.idle = threading.Condition(self.lock)
        self.inflight = 0
        # Producer slots live until the entire PD group shuts down. Their keys
        # never move. Only cache virtual mappings, not the slot contents.
        self.mappings = {}
        self.map_lock = threading.Lock()
        try:
            for _ in range(4 if producer else 2):
                slot = Slot(self.lib, device, producer)
                self.slots.append(slot)
                self.free.put(slot)
            # Compile both paths outside actual traffic, before graph capture.
            sample = torch.arange(8192, device=f'npu:{device}', dtype=torch.int32)
            dest = torch.empty_like(sample)
            torch.npu.current_stream().synchronize()
            slot.move([(sample.data_ptr()+i*2048,2048) for i in range(16)], True)
            slot.move([(dest.data_ptr()+i*2048,2048) for i in range(16)], False)
            if not torch.equal(sample.cpu(),dest.cpu()):
                raise RuntimeError("PCIe pack/scatter self-check failed")
            if producer:
                self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.listener.bind(self.path(port))
                self.listener.listen(64)
                self.listener.settimeout(1)
                for slot in self.slots:
                    t = threading.Thread(target=self.serve, args=(slot,), daemon=True, name='pcie-kv')
                    t.start()
                    self.threads.append(t)
            LOG.info("PCIe IPC ready: producer=%s slots=%d",producer,len(self.slots))
        except BaseException:
            self.close()
            raise

    def get_rpc_port(self):
        return self.port

    def path(self, port):
        return str(self.directory / f"pcie-{int(port)}.sock")

    def register(self, pointers, sizes):
        self.regions = tuple((int(a), int(a)+int(n)) for a,n in zip(pointers,sizes,strict=True))

    def validate(self, spans):
        for addr,n in spans:
            if n <= 0 or not any(lo <= addr and addr+n <= hi for lo,hi in self.regions):
                raise ValueError('PCIe KV span outside registered region')

    def serve(self, slot):
        torch.npu.set_device(self.device)
        while not self.stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                if not self.stop.is_set():
                    LOG.exception("PCIe listener failed")
                return
            with conn:
                exposed = False
                try:
                    conn.settimeout(TIMEOUT)
                    check_peer(conn)
                    magic,pid,count = HELLO.unpack(recv(conn, HELLO.size))
                    if magic != b'PC01' or pid <= 0 or not 0 < count <= MAX_SPANS:
                        raise ValueError('Invalid PCIe handshake')
                    spans = list(SPAN.iter_unpack(recv(conn,count*SPAN.size)))
                    if sum(n for _,n in spans) > MAX_BYTES:
                        raise ValueError('PCIe KV size exceeded')
                    self.validate(spans)
                    slot.allow(pid)
                    slot.move(spans,True)
                    exposed = True
                    conn.sendall(slot.key)
                    if recv(conn,1) != b'A':
                        raise ConnectionError('Missing PCIe read ACK')
                    exposed = False
                except Exception:
                    LOG.exception("PCIe KV producer failed")
                    if exposed:
                        # Never overwrite or release an unacknowledged DMA source.
                        self.quarantine.add(slot)
                        return

    def pull(self, port, spans, size):
        local = [(a,n) for a,_,n in spans]
        self.validate(local)
        slot = self.free.get(timeout=TIMEOUT)
        try:
            with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as conn:
                conn.settimeout(TIMEOUT)
                conn.connect(self.path(port))
                check_peer(conn)
                conn.sendall(HELLO.pack(b'PC01',self.pid,len(spans)) +
                             b''.join(SPAN.pack(a,n) for _,a,n in spans))
                key = recv(conn,KEY_SIZE)
                with self.map_lock:
                    if key not in self.mappings:
                        if len(self.mappings) >= 32:
                            raise RuntimeError('Unexpected replacement of PCIe producer slots')
                        mapped = c.c_void_p()
                        checked(self.lib.aclrtIpcMemImportByKey,c.byref(mapped),key,ENABLE_PEER)
                        self.mappings[key] = mapped
                    mapped = self.mappings[key]
                checked(self.lib.aclrtMemcpy,slot.base,size,mapped,size,D2D)
                conn.sendall(b'A')
            slot.move(local, False)
        finally:
            self.free.put(slot)

    def batch_transfer_sync_read(self, session, local_addresses, remote_addresses, sizes):
        with self.idle:
            if self.stop.is_set() or self.producer:
                return -1
            self.inflight += 1
        try:
            torch.npu.set_device(self.device)
            port = int(session.rsplit(':',1)[1])
            if not 0 < port <= 65535:
                raise ValueError("Invalid PCIe port")
            total = 0
            for spans, size in chunks(local_addresses,remote_addresses,sizes):
                self.pull(port,spans,size)
                total += size
            if total and not self.logged:
                LOG.info("PCIe IPC pull OK: bytes=%d peer=%d", total, port)
                self.logged = True
            return 0
        except Exception:
            LOG.exception("PCIe KV pull failed")
            return -1
        finally:
            with self.idle:
                self.inflight -= 1
                self.idle.notify_all()

    def close(self):
        self.stop.set()
        torch.npu.set_device(self.device)
        if self.listener is not None:
            self.listener.close()
            for thread in self.threads:
                thread.join()
            Path(self.path(self.port)).unlink(missing_ok=True)
        with self.idle:
            self.idle.wait_for(lambda:not self.inflight)
        for key in list(self.mappings):
            checked(self.lib.aclrtIpcMemClose,key)
            del self.mappings[key]
        for slot in self.slots:
            if slot not in self.quarantine:
                slot.close()
