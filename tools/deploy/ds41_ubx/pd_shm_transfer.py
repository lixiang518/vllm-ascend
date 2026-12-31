"""Stage same-container Ascend KV reads in anonymous host memory."""

import ctypes
import fcntl
import logging
import mmap
import os
from pathlib import Path
import socket
import struct
import threading


LOG = logging.getLogger(__name__)
MAX_BYTES = 16 * 1024 * 1024
MAX_SPANS = 4096
HEADER = struct.Struct("!I")
SPAN = struct.Struct("!QQ")
PEER = struct.Struct("3i")
HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2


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
        self.logged_transfer = False
        library = ctypes.CDLL("libascendcl.so")
        self.memcpy = library.aclrtMemcpy
        self.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.memcpy.restype = ctypes.c_int
        if producer:
            self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.listener.bind(self.socket_path(port))
            self.listener.listen()
            self.listener.settimeout(1)
            threading.Thread(target=self.serve, name="pd-shm-kv", daemon=True).start()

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

    def serve_read(self, connection):
        _, uid, _ = PEER.unpack(connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, PEER.size))
        if uid != os.geteuid():
            raise PermissionError("Shared-memory KV peer must run as the same user")
        header, descriptors, flags, _ = socket.recv_fds(connection, HEADER.size, 1)
        try:
            if len(descriptors) != 1 or flags & socket.MSG_CTRUNC:
                raise ValueError("Shared-memory KV read requires one memory descriptor")
            count, = HEADER.unpack(header + recv_exact(connection, HEADER.size - len(header)))
            if not 0 < count <= MAX_SPANS:
                raise ValueError("Invalid shared-memory KV span count")
            spans = list(SPAN.iter_unpack(recv_exact(connection, count * SPAN.size)))
            size = sum(length for _, length in spans)
            if not 0 < size <= MAX_BYTES or os.fstat(descriptors[0]).st_size != size:
                raise ValueError("Invalid shared-memory KV buffer size")
            seals = fcntl.fcntl(descriptors[0], fcntl.F_GET_SEALS)
            if seals & (fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW) != (fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW):
                raise ValueError("Shared-memory KV buffer may change size")
            for address, length in spans:
                self.check_range(address, length)
            with mmap.mmap(descriptors[0], size) as memory:
                destination = ctypes.addressof(ctypes.c_char.from_buffer(memory))
                for address, length in spans:
                    self.copy(destination, address, length, DEVICE_TO_HOST)
                    destination += length
        finally:
            for descriptor in descriptors:
                os.close(descriptor)

    def batch_transfer_sync_read(self, session, sources, destinations, sizes):
        import torch

        try:
            port = int(session.rsplit(":", 1)[1])
            if not 0 < port <= 65535:
                raise ValueError("Invalid shared-memory KV peer port")
            torch.npu.set_device(self.device)
            total = 0
            for spans, size in transfer_chunks(sources, destinations, sizes):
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
        for _, address, length in spans:
            self.check_range(address, length)
        descriptor = os.memfd_create("pd-kv", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            os.ftruncate(descriptor, size)
            fcntl.fcntl(descriptor, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW)
            payload = b"".join(SPAN.pack(source, length) for source, _, length in spans)
            with mmap.mmap(descriptor, size) as memory, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(30)
                connection.connect(self.socket_path(port))
                header = HEADER.pack(len(spans))
                sent = socket.send_fds(connection, [header], [descriptor])
                connection.sendall(header[sent:] + payload)
                if recv_exact(connection, 1) != b"\x00":
                    raise RuntimeError("Shared-memory KV peer rejected the read")
                source = ctypes.addressof(ctypes.c_char.from_buffer(memory))
                for _, address, length in spans:
                    self.copy(address, source, length, HOST_TO_DEVICE)
                    source += length
        finally:
            os.close(descriptor)

    def close(self):
        if self.listener is not None:
            self.stopped.set()
            self.listener.close()
            Path(self.socket_path(self.port)).unlink(missing_ok=True)
