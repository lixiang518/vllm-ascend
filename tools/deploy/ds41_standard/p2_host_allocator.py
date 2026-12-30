"""P-only Engram host allocation and chunk registration workaround.

The on-device address table already indexes CHUNK_ROWS-sized regions. Register
those regions separately and publish each actual device alias, preserving the
native MXFP8 format, kernels, TP/DP/PCP groups and checkpoint loader.

When both prefill engines run on the same node, prefill-1 attaches to the host
tables created by prefill-0 and waits for its load markers instead of keeping a
second ~196 GiB copy of the Engram tables in host memory.
"""
import ctypes
import json
import mmap
import os
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm_ascend.worker.worker import NPUWorker


class AlignedMemfdSharedMemory:
    """Same-file, shared CPU tables using per-process 2 MiB-aligned VMAs."""
    ALIGNMENT=2**21
    def __init__(self,name=None,create=False,size=0):
        self._fd=None;self._reserved=None;self._buf=None;self._array=None
        if create:
            self._fd=os.memfd_create('p2-engram',os.MFD_CLOEXEC)
            os.ftruncate(self._fd,size)
            self.name=f'memfd-{os.getpid()}-{self._fd}'
        else:
            _,pid,fd=name.split('-')
            self._fd=os.open(f'/proc/{int(pid)}/fd/{int(fd)}',os.O_RDWR)
            self.name=name
        self.size=os.fstat(self._fd).st_size
        self._map_size=(self.size+4095)//4096*4096
        self._reserved_size=self._map_size+2*self.ALIGNMENT
        self._libc=ctypes.CDLL(None,use_errno=True)
        self._libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
        self._libc.mmap.restype=ctypes.c_void_p
        self._libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t];self._libc.munmap.restype=ctypes.c_int
        self._libc.madvise.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int];self._libc.madvise.restype=ctypes.c_int
        try:
            self._reserved=self._libc.mmap(None,self._reserved_size,0,mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS,-1,0)
            if self._reserved==ctypes.c_void_p(-1).value:self._reserved=None;raise OSError(ctypes.get_errno(),'memfd reservation failed')
            self.address=(self._reserved+self.ALIGNMENT-1)//self.ALIGNMENT*self.ALIGNMENT
            mapped=self._libc.mmap(ctypes.c_void_p(self.address),self._map_size,mmap.PROT_READ|mmap.PROT_WRITE,
                                   mmap.MAP_SHARED|0x10,self._fd,0)
            if mapped!=self.address:raise OSError(ctypes.get_errno(),'memfd mapping failed')
            self._array=(ctypes.c_ubyte*self.size).from_address(self.address)
            self._array.madvise=self._madvise
            self._buf=memoryview(self._array)
            self._madvise(mmap.MADV_HUGEPAGE,0,self._map_size)
        except BaseException:
            self.close();raise

    @property
    def buf(self):return self._buf

    def _madvise(self,advice,start=0,length=0):
        rc=self._libc.madvise(ctypes.c_void_p(self.address+start),length or self._map_size,advice)
        if rc:raise OSError(ctypes.get_errno(),'memfd madvise failed')

    def unlink(self):
        # No named filesystem object exists; all attached ranks own an FD.
        pass

    def close(self):
        if self._buf is not None:self._buf.release();self._buf=None
        self._array=None
        if self._reserved is not None:self._libc.munmap(ctypes.c_void_p(self._reserved),self._reserved_size);self._reserved=None
        if self._fd is not None:os.close(self._fd);self._fd=None


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _wait_for_file(path: Path, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while True:
        if path.exists():
            try:
                return path.read_text()
            except FileNotFoundError:
                pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out after {timeout:.0f}s waiting for {path}")
        time.sleep(0.2)


class ChunkedHostLibrary:
    def __init__(self,native):
        self.native=native
        self.allocations={}
        self.registrations={}
        self.chunk_bytes=None
        self._deferred_tasks=None
        self._deferred_started=None
        self._share_ctx=None
        self._worker=None
        self._worker_lock=threading.Lock()
        self._work=queue.Queue()
        self._pending=[]
        self._pending_lock=threading.Lock()

    def __getattr__(self,name):return getattr(self.native,name)

    def aclrtMallocHost(self,output,size,flags):
        region=mmap.mmap(-1,int(size),flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS)
        try:
            region.madvise(mmap.MADV_HUGEPAGE)
            address=ctypes.addressof(ctypes.c_char.from_buffer(region))
            ctypes.cast(output,ctypes.POINTER(ctypes.c_void_p))[0]=ctypes.c_void_p(address)
            self.allocations[address]=region
            logger.info('P-only anonymous Engram backing bytes=%d',size)
            return 0
        except BaseException:
            region.close();raise

    def aclrtFreeHost(self,pointer):
        self.allocations.pop(pointer.value).close()
        return 0

    def touch(self,address,size):
        # Prefault synchronously before checkpoint loading so the zero fill can
        # never race with rank-0 copies into the shared host table.
        started=time.monotonic()
        logger.info('P-only host touch start bytes=%d',size)
        ctypes.memset(ctypes.c_void_p(address),0,size)
        logger.info('P-only host touch done seconds=%.3f',time.monotonic()-started)

    def _register_chunks(self,address,size,flags,chunk_bytes):
        assert chunk_bytes and chunk_bytes>0
        chunks=[]
        started=time.monotonic()
        for offset in range(0,size,chunk_bytes):
            p=ctypes.c_void_p(address+offset);amount=min(chunk_bytes,size-offset)
            rc=self.native.aclrtHostRegisterV2(p,amount,flags)
            if rc:
                for registered in reversed(chunks):self.native.aclrtHostUnregister(ctypes.c_void_p(registered))
                return rc
            chunks.append(p.value)
            if len(chunks)==1 or len(chunks)%8==0:
                logger.info('P-only registration progress chunks=%d bytes=%d seconds=%.3f',len(chunks),offset+amount,time.monotonic()-started)
        self.registrations[address]=chunks
        logger.info('P-only Engram registered bytes=%d chunks=%d chunk_bytes=%d',size,len(chunks),chunk_bytes)
        return 0

    def aclrtHostRegisterV2(self,pointer,size,flags):
        # While a buffer is under construction, record the request and let it
        # run on the background thread together with checkpoint loading.
        if self._deferred_tasks is not None:
            self._deferred_tasks.append((pointer.value,int(size),int(flags),self.chunk_bytes))
            return 0
        return self._register_chunks(pointer.value,int(size),int(flags),self.chunk_bytes)

    def aclrtHostGetDevicePointer(self,pointer,out,flags):
        if self._deferred_tasks is not None:
            # Placeholder alias until the deferred registration finishes; the
            # real per-chunk device addresses replace it before first use.
            ctypes.cast(out,ctypes.POINTER(ctypes.c_void_p))[0]=ctypes.c_void_p(pointer.value)
            return 0
        return self.native.aclrtHostGetDevicePointer(pointer,out,flags)

    def aclrtHostUnregister(self,pointer):
        chunks=self.registrations[pointer.value]
        while chunks:
            rc=self.native.aclrtHostUnregister(ctypes.c_void_p(chunks[-1]))
            if rc:return rc
            chunks.pop()
        self.registrations.pop(pointer.value)
        return 0

    def device_address(self,address):
        mapped=ctypes.c_void_p()
        rc=self.native.aclrtHostGetDevicePointer(ctypes.c_void_p(address),ctypes.byref(mapped),0)
        if rc:raise RuntimeError(f'Chunk host mapping failed: rc={rc}')
        return mapped.value

    def _worker_loop(self):
        while True:
            item=self._work.get()
            if item is None:
                return
            tasks,base_address,rows_per_chunk,num_chunks,device_index,result=item
            try:
                # A fresh thread starts with the default visible device; bind it
                # to the worker's device before registering host memory.
                with torch.npu.device(device_index):
                    for address,size,flags,chunk_bytes in tasks:
                        rc=self._register_chunks(address,size,flags,chunk_bytes)
                        if rc:
                            raise RuntimeError(f'P-only Engram host register failed: rc={rc} size={size}')
                    result['aliases']=[self.device_address(base_address+row*rows_per_chunk)
                                       for row in range(num_chunks)]
            except BaseException as exc:
                result['error']=f'{type(exc).__name__}: {exc}'
            finally:
                result['done'].set()

    def _register_buffer_async(self,buffer,tasks,base_address,rows_per_chunk,num_chunks,device_index):
        result={'done':threading.Event()}
        with self._worker_lock:
            if self._worker is None:
                self._worker=threading.Thread(target=self._worker_loop,name='p2-host-register',daemon=True)
                self._worker.start()
        self._work.put((tasks,base_address,rows_per_chunk,num_chunks,device_index,result))
        with self._pending_lock:
            self._pending.append((buffer,result))

    def wait_registrations(self):
        with self._pending_lock:
            pending,self._pending=self._pending,[]
        failures=[]
        for buffer,result in pending:
            result['done'].wait()
            error=result.get('error')
            if error is None:
                aliases=result.get('aliases') or []
                if buffer.ptrs is not None and len(aliases)==int(buffer.ptrs.numel()):
                    with torch.npu.device(buffer.ptrs.device):
                        buffer.ptrs.copy_(torch.tensor(aliases,dtype=torch.int64,device=buffer.ptrs.device))
                else:
                    error='missing device aliases after host registration'
            group=getattr(buffer,'group',None)
            if group is not None:
                errors=[None]*group.world_size
                dist.all_gather_object(errors,error,group=group.cpu_group)
                combined='; '.join(
                    f'rank {dist.get_global_rank(group.cpu_group,index)}: {failure}'
                    for index,failure in enumerate(errors) if failure is not None
                )
                if combined:failures.append(combined)
            elif error is not None:
                failures.append(error)
        if failures:
            raise RuntimeError('P-only Engram host registration failed: '+' | '.join(failures))
        if pending:
            torch.npu.synchronize()
            logger.info('P-only deferred Engram host registration ready buffers=%d seconds=%.3f',
                        len(pending),time.monotonic()-self._deferred_started)


def install_chunked_engram_host():
    from vllm_ascend.models.deepseek_v41.engram import embedding,npu
    library=ChunkedHostLibrary(npu._host_library())
    library._deferred_started=time.monotonic()
    original_private=npu.HostUvaBuffer;original_shared=npu.SharedUvaBuffer

    worker_name=os.environ.get("PD_WORKER_NAME","")
    share_dir_raw=os.environ.get("PD_ENGRAM_SHARE_DIR")
    share_dir=Path(share_dir_raw) if share_dir_raw else None
    share_wait=float(os.environ.get("PD_ENGRAM_SHARE_WAIT","1800"))
    share_role=None
    if share_dir is not None:
        if worker_name=="prefill-0":
            share_role="owner"
        elif worker_name=="prefill-1":
            share_role="member"
        share_dir.mkdir(parents=True,exist_ok=True)
        logger.info("Shared Engram host tables enabled worker=%s role=%s dir=%s",
                    worker_name,share_role,share_dir)

    class SharedMemoryRouter:
        def __new__(cls,name=None,create=False,size=0):
            ctx=library._share_ctx
            if create and ctx is not None and ctx.get("role")=="member":
                key=ctx["key"]
                ready_file=share_dir/f"{key}.ready"
                backing_name=_wait_for_file(ready_file,share_wait).strip()
                if not backing_name.startswith("memfd-"):
                    raise RuntimeError(f"Invalid shared Engram backing name for {key}: {backing_name!r}")
                logger.info("Shared Engram table %s attaches to prefill-0 backing %s",key,backing_name)
                return AlignedMemfdSharedMemory(name=backing_name)
            return AlignedMemfdSharedMemory(name=name,create=create,size=size)

    npu.shared_memory=SimpleNamespace(SharedMemory=SharedMemoryRouter)

    if share_role is not None:
        original_load_checkpoint=embedding.AscendParallelEngramEmbedding.load_checkpoint

        def shared_load_checkpoint(self,model_path,key,chunk_rows=65536):
            layer=getattr(self,"checkpoint_layer_id",None)
            group=getattr(self,"_shared_group",None)
            if layer is None or group is None:
                return original_load_checkpoint(self,model_path,key,chunk_rows)
            marker=share_dir/f"L{layer}.loaded.json"
            if share_role=="owner":
                error=None
                try:
                    return original_load_checkpoint(self,model_path,key,chunk_rows)
                except BaseException as exc:
                    error=f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    if group.rank_in_group==0:
                        _atomic_write(marker,json.dumps({"ok":error is None,"key":key,"error":error}))
                        logger.info("Shared Engram table L%s load published for prefill-1 ok=%s",
                                    layer,error is None)
            error=None
            if group.rank_in_group==0:
                try:
                    payload=json.loads(_wait_for_file(marker,share_wait))
                    if not payload.get("ok"):
                        raise RuntimeError(f"Engram owner load failed: {payload.get('error')}")
                    logger.info("Shared Engram table L%s ready from prefill-0; skipping duplicate load",layer)
                except BaseException as exc:
                    error=f"{type(exc).__name__}: {exc}"
            errors=[None]*group.world_size
            dist.all_gather_object(errors,error,group=group.cpu_group)
            failures="; ".join(
                f"rank {dist.get_global_rank(group.cpu_group,index)}: {failure}"
                for index,failure in enumerate(errors) if failure is not None
            )
            if failures:
                raise RuntimeError(f"Engram shared load failed: {failures}")

        embedding.AscendParallelEngramEmbedding.load_checkpoint=shared_load_checkpoint

    class ChunkedBufferMixin:
        def __init__(self,shape,dtype,*args,**kwargs):
            row_bytes=int(torch.Size(shape[1:]).numel())*torch.empty((),dtype=dtype).element_size()
            rows_per_chunk=npu.CHUNK_ROWS*row_bytes
            library.chunk_bytes=rows_per_chunk
            layer_id=kwargs.get("checkpoint_layer_id")
            buffer_name=args[2] if len(args)>=4 else kwargs.get("buffer_name")
            share_ctx=None
            if (share_role is not None and share_dir is not None and layer_id is not None
                    and isinstance(buffer_name,str) and buffer_name.lstrip("_") in ("codes_uva","scales_uva")):
                share_ctx={"role":share_role,"key":f"L{layer_id}_{buffer_name.lstrip('_')}"}
            library._share_ctx=share_ctx
            library._deferred_tasks=[]
            try:
                super().__init__(shape,dtype,*args,**kwargs)
            finally:
                tasks=library._deferred_tasks or []
                library._deferred_tasks=None
                library._share_ctx=None
            if share_ctx is None or share_ctx["role"]!="member":
                for address,size,_flags,_chunk_bytes in tasks:
                    library.touch(address,size)
            if share_ctx is not None and share_ctx["role"]=="owner":
                group=getattr(self,"group",None)
                if (group is None or group.rank_in_group==0) and getattr(self,"shm",None) is not None:
                    _atomic_write(share_dir/f"{share_ctx['key']}.ready",self.shm.name)
                    logger.info("Shared Engram table %s backing %s published",
                                share_ctx["key"],self.shm.name)
            # Keep placeholder aliases invalid until registration publishes the
            # real per-chunk device addresses (well before profiling runs).
            if self.ptrs is not None:
                self.ptrs.zero_()
            num_chunks=int(self.ptrs.numel()) if self.ptrs is not None else 0
            if self.ptrs is not None and self.ptrs.device.index is not None:
                device_index=self.ptrs.device.index
            else:
                device_index=torch.npu.current_device()
            library._register_buffer_async(self,tasks,self.pointer.value,rows_per_chunk,num_chunks,device_index)
    class ChunkedPrivate(ChunkedBufferMixin,original_private):pass
    class ChunkedShared(ChunkedBufferMixin,original_shared):pass
    npu._host_library=lambda:library
    embedding.HostUvaBuffer=ChunkedPrivate
    embedding.SharedUvaBuffer=ChunkedShared
    return library


class ChunkedHostWorker(NPUWorker):
    def load_model(self):
        assert self.vllm_config.kv_transfer_config.is_kv_producer
        assert self.vllm_config.engram_config.cpu_offload
        library=install_chunked_engram_host()
        result=super().load_model()
        # Join the deferred host registrations after the checkpoint has been
        # loaded, before memory profiling or engine warmup can touch the tables.
        library.wait_registrations()
        return result
