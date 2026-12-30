"""Stage same-container Ascend KV reads in anonymous host memory."""

import ctypes
from collections import OrderedDict
from contextlib import contextmanager
import fcntl
import logging
import mmap
import os
from pathlib import Path
import socket
import struct
import threading


LOG = logging.getLogger(__name__)
MAX_BYTES = 32 * 1024 * 1024
MAX_SPANS = 4096
HEADER = struct.Struct("!I")
SPAN = struct.Struct("!QQ")
PEER = struct.Struct("3i")
HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2
STAGING_POOL_SIZE = 4
PRODUCER_CACHE_SIZE = 64


class StagingBuffer:
    """A sealed, prefaulted mapping registered once for repeated KV reads."""

    def __init__(self, size, register, unregister):
        self.descriptor = os.memfd_create("pd-kv", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        self.memory = None
        self.registered = False
        self.unregister = unregister
        try:
            os.ftruncate(self.descriptor, size)
            fcntl.fcntl(self.descriptor, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW)
            self.memory = mmap.mmap(self.descriptor, size)
            self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.memory))
            for offset in range(0, size, mmap.PAGESIZE):
                self.memory[offset] = 0
            self.registered = bool(register and register(self.base, size))
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.registered:
            self.unregister(self.base)
            self.registered = False
        if self.memory is not None:
            self.memory.close()
            self.memory = None
        if self.descriptor is not None:
            os.close(self.descriptor)
            self.descriptor = None


class StagingPool:
    def __init__(self, size, register, unregister, limit=STAGING_POOL_SIZE):
        self.factory = lambda: StagingBuffer(size, register, unregister)
        self.condition = threading.Condition()
        self.free = []
        self.closed = False
        try:
            for _ in range(limit):
                self.free.append(self.factory())
        except BaseException:
            self.close()
            raise

    def acquire(self):
        with self.condition:
            if not self.condition.wait_for(lambda: self.closed or self.free, timeout=30):
                raise TimeoutError("KV staging pool unavailable")
            if self.closed:
                raise RuntimeError("KV staging pool closed")
            return self.free.pop()

    def release(self, buffer, confirmed=True):
        # An unacknowledged peer can still write its mapping. Retire that inode.
        if not confirmed:
            buffer.close()
            with self.condition:
                if self.closed:
                    return
            try:
                buffer = self.factory()
            except BaseException:
                self.close()
                raise
        with self.condition:
            if self.closed:
                buffer.close()
            else:
                self.free.append(buffer)
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            for buffer in self.free:
                buffer.close()
            self.free.clear()
            self.condition.notify_all()


class ProducerStaging:
    """Lease cached mappings so eviction cannot close an in-flight writer."""

    def __init__(self, limit=PRODUCER_CACHE_SIZE):
        self.limit = limit
        self.cache = OrderedDict()
        self.lock = threading.Lock()

    @contextmanager
    def mapping(self, fd):
        stat = os.fstat(fd)
        key = (stat.st_dev, stat.st_ino)
        with self.lock:
            entry = self.cache.pop(key, None)
            if entry is None:
                entry = [mmap.mmap(fd, stat.st_size), 0]
            entry[1] += 1
            self.cache[key] = entry
        try:
            yield entry[0]
        finally:
            with self.lock:
                entry[1] -= 1
                for old_key, old_entry in list(self.cache.items()):
                    if len(self.cache) <= self.limit:
                        break
                    if old_entry[1] == 0:
                        old_entry[0].close()
                        del self.cache[old_key]

    def close(self):
        with self.lock:
            if any(entry[1] for entry in self.cache.values()):
                raise RuntimeError("KV producer mappings still in use")
            for memory, _ in self.cache.values():
                memory.close()
            self.cache.clear()


def recv_exact(connection, size):
    result = bytearray(size)
    view = memoryview(result)
    while view:
        count = connection.recv_into(view)
        if not count:
            raise ConnectionError("Shared-memory KV peer closed the socket")
        view = view[count:]
    return result


def transfer_chunks(sources, destinations, sizes):
    chunk = []
    used = 0
    for source, destination, size in zip(sources, destinations, sizes, strict=True):
        if size < 0:
            raise ValueError("Shared-memory KV span size cannot be negative")
        while size:
            amount = min(size, MAX_BYTES - used)
            chunk.append((source, destination, amount))
            used += amount
            source, destination, size = source + amount, destination + amount, size - amount
            if used == MAX_BYTES or len(chunk) == MAX_SPANS:
                yield chunk, used
                chunk, used = [], 0
    if chunk:
        yield chunk, used


class SharedMemoryTransfer:
    def __init__(self, directory, port, device, producer):
        self.directory = Path(directory)
        self.port = port
        self.device = device
        self.regions = ()
        self.listener = None
        self.stopped = threading.Event()
        self.threads = []
        self.connections = set()
        self.connections_lock = threading.Lock()
        self.logged_transfer = False
        library = ctypes.CDLL("libascendcl.so")
        self.memcpy = library.aclrtMemcpy
        self.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.memcpy.restype = ctypes.c_int
        self.batch = getattr(library, "aclrtMemcpyBatch", None)
        if self.batch is not None:
            pointer = ctypes.c_void_p
            self.batch.argtypes = [pointer, pointer, pointer, pointer, ctypes.c_size_t,
                                   pointer, pointer, ctypes.c_size_t, pointer]
            self.batch.restype = ctypes.c_int
        self.host_register = getattr(library, "aclrtHostRegister", None)
        self.host_unregister = getattr(library, "aclrtHostUnregister", None)
        if self.host_register is not None and self.host_unregister is not None:
            self.host_register.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
                                          ctypes.POINTER(ctypes.c_void_p)]
            self.host_register.restype = ctypes.c_int
            self.host_unregister.argtypes = [ctypes.c_void_p]
            self.host_unregister.restype = ctypes.c_int
        import torch
        torch.npu.set_device(self.device)
        self.staging = (ProducerStaging() if producer else
                        StagingPool(MAX_BYTES, self.register_host, self.unregister_host))
        self.packer = None
        if producer and os.environ.get("PD_KV_PACK", "1") == "1":
            from relay_pack import Packer
            self.packer = Packer(self.device, MAX_BYTES)
            sentinel = torch.arange(8192, dtype=torch.int32, device=f"npu:{self.device}")
            torch.npu.current_stream().synchronize()
            out = ctypes.create_string_buffer(32768)
            self.packer.copy(ctypes.addressof(out),
                             [(sentinel.data_ptr(), 16384), (sentinel.data_ptr() + 16384, 16384)], self.copy)
            if out.raw != sentinel.cpu().numpy().tobytes():
                raise RuntimeError("Packed KV self-check failed")
            LOG.info("Pack self-check passed")
        if producer:
            self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.listener.bind(self.socket_path(port))
            self.listener.listen()
            self.listener.settimeout(1)
            for index in range(4):
                thread = threading.Thread(target=self.serve, name=f"pd-shm-kv-{index}", daemon=True)
                self.threads.append(thread)
                thread.start()

    def register_host(self, address, size):
        if self.host_register is None or self.host_unregister is None:
            return False
        result = self.host_register(address, size, 0, ctypes.byref(ctypes.c_void_p()))
        if result:
            LOG.warning("KV staging registration unavailable: bytes=%d rc=%d", size, result)
        return result == 0

    def unregister_host(self, address):
        result = self.host_unregister(address)
        if result:
            raise RuntimeError(f"KV host unregister failed: rc={result}")

    def socket_path(self, port):
        return str(self.directory / f"{port}.sock")

    def get_rpc_port(self):
        return self.port

    def register(self, pointers, sizes):
        self.regions = tuple((pointer, pointer + size) for pointer, size in zip(pointers, sizes, strict=True))

    def check_range(self, address, size):
        if size <= 0 or not any(start <= address and address + size <= end for start, end in self.regions):
            raise ValueError("Shared-memory KV span is outside the registered storage")

    def copy(self, destination, source, size, kind):
        result = self.memcpy(destination, size, source, size, kind)
        if result:
            raise RuntimeError(f"Ascend shared-memory KV memcpy failed: kind={kind}, bytes={size}, rc={result}")

    def copy_many(self, base, spans, outbound):
        """Batch disjoint destinations; preserve write order for overlapping ranges."""
        addresses, lengths = zip(*spans)
        positions = []
        for length in lengths:
            positions.append(base)
            base += length
        ordered = sorted(spans)
        overlap = not outbound and any(a + length > b for (a, length), (b, _) in zip(ordered, ordered[1:]))
        vector = ctypes.c_void_p * len(spans)
        host, device = vector(*positions), vector(*addresses)
        sizes = (ctypes.c_size_t * len(spans))(*lengths)
        dst, src = (host, device) if outbound else (device, host)
        kind = DEVICE_TO_HOST if outbound else HOST_TO_DEVICE
        if self.batch is not None and not overlap:
            locations = (0, 0, int(self.device), 1) if outbound else (int(self.device), 1, 0, 0)
            attributes = (ctypes.c_uint32 * 8)(*locations)
            index, failed = ctypes.c_size_t(), ctypes.c_size_t()
            result = self.batch(dst, sizes, src, sizes, len(spans), attributes, ctypes.byref(index),
                                1, ctypes.byref(failed))
            if not result:
                return
            LOG.warning("KV batch fallback: rc=%d index=%d", result, failed.value)
        for destination, source, length in zip(dst, src, lengths):
            self.copy(destination, source, length, kind)

    def serve(self):
        import torch

        while not self.stopped.is_set():
            try:
                connection, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                if not self.stopped.is_set():
                    LOG.exception("Shared-memory KV listener stopped")
                return
            with connection:
                with self.connections_lock:
                    if self.stopped.is_set():
                        return
                    self.connections.add(connection)
                connection.settimeout(30)
                try:
                    torch.npu.set_device(self.device)
                    self.serve_read(connection)
                    connection.sendall(b"\x00")
                except Exception:
                    LOG.exception("Shared-memory KV producer could not serve a read")
                    try:
                        connection.sendall(b"\x01")
                    except OSError:
                        pass
                finally:
                    with self.connections_lock:
                        self.connections.discard(connection)

    def serve_read(self, connection):
        _, uid, _ = PEER.unpack(connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, PEER.size))
        if uid != os.geteuid():
            raise PermissionError("Shared-memory KV peer must run as the same user")
        header, descriptors, flags, _ = socket.recv_fds(connection, HEADER.size, 1, socket.MSG_CMSG_CLOEXEC)
        try:
            if len(descriptors) != 1 or flags & socket.MSG_CTRUNC:
                raise ValueError("Shared-memory KV read requires one memory descriptor")
            count, = HEADER.unpack(header + recv_exact(connection, HEADER.size - len(header)))
            if not 0 < count <= MAX_SPANS:
                raise ValueError("Invalid shared-memory KV span count")
            spans = list(SPAN.iter_unpack(recv_exact(connection, count * SPAN.size)))
            size = sum(length for _, length in spans)
            if not 0 < size <= MAX_BYTES or not size <= os.fstat(descriptors[0]).st_size <= MAX_BYTES:
                raise ValueError("Invalid shared-memory KV buffer size")
            seals = fcntl.fcntl(descriptors[0], fcntl.F_GET_SEALS)
            if seals & (fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW) != (fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW):
                raise ValueError("Shared-memory KV buffer may change size")
            for address, length in spans:
                self.check_range(address, length)
            with self.staging.mapping(descriptors[0]) as memory:
                destination = ctypes.addressof(ctypes.c_char.from_buffer(memory))
                if self.packer is not None and count >= 16 and all((a | n) & 31 == 0 for a, n in spans):
                    self.packer.copy(destination, spans, self.copy)
                    if not getattr(self, "logged_pack", False):
                        LOG.info("Packed KV active: spans=%d bytes=%d", count, size)
                        self.logged_pack = True
                else:
                    self.copy_many(destination, spans, True)
        finally:
            for descriptor in descriptors:
                os.close(descriptor)

    def batch_transfer_sync_read(self, session, local_addresses, remote_addresses, sizes):
        import torch

        try:
            port = int(session.rsplit(":", 1)[1])
            if not 0 < port <= 65535:
                raise ValueError("Invalid shared-memory KV peer port")
            torch.npu.set_device(self.device)
            total = 0
            # Mooncake READ lists the local buffers before the remote buffers.
            for spans, size in transfer_chunks(remote_addresses, local_addresses, sizes):
                self.read_chunk(port, spans, size)
                total += size
            if total and not self.logged_transfer:
                LOG.info("First shared-memory KV read completed: bytes=%d peer=%d", total, port)
                self.logged_transfer = True
            return 0
        except Exception:
            LOG.exception("Shared-memory KV read failed")
            return -1

    def read_chunk(self, port, spans, size):
        if not 0 < size <= MAX_BYTES or sum(length for _, _, length in spans) != size:
            raise ValueError("Invalid KV chunk size")
        for _, address, length in spans:
            self.check_range(address, length)
        staging = self.staging.acquire()
        confirmed = False
        try:
            payload = b"".join(SPAN.pack(source, length) for source, _, length in spans)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(30)
                connection.connect(self.socket_path(port))
                header = HEADER.pack(len(spans))
                sent = socket.send_fds(connection, [header], [staging.descriptor])
                connection.sendall(header[sent:] + payload)
                if recv_exact(connection, 1) != b"\x00":
                    raise RuntimeError("Shared-memory KV peer rejected the read")
                confirmed = True
                self.copy_many(staging.base, [(address, length) for _, address, length in spans], False)
        finally:
            self.staging.release(staging, confirmed)

    def close(self):
        import torch
        torch.npu.set_device(self.device)
        self.stopped.set()
        if self.listener is not None:
            self.listener.close()
            with self.connections_lock:
                for connection in self.connections:
                    try:
                        connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            for thread in self.threads:
                thread.join()
            Path(self.socket_path(self.port)).unlink(missing_ok=True)
        self.staging.close()
        self.packer = None
