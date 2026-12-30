"""Mooncake V2 scheduler with a PCIe IPC data plane, same host only."""
import os
import torch
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import MooncakeSFACompatibleConnector


class PcieWorker(MooncakePullConnectorWorker):
    def _get_transfer_engine(self, device_name):
        from pd_pcie_transfer import PcieTransfer
        return PcieTransfer(os.environ["PD_PCIE_SOCKET_DIR"], self.handshake_port,
                            torch.npu.current_device(), self.kv_transfer_config.is_kv_producer)

    def _register_transfer_buffers(self, ptrs, lengths):
        self.engine.register(ptrs, lengths)


class MooncakeConnectorV2(MooncakeSFACompatibleConnector):
    def __new__(cls, vllm_config, role, kv_cache_config):
        if cls._uses_sparse_offload(vllm_config) or vllm_config.kv_transfer_config.kv_connector_extra_config.get("use_layerwise"):
            raise ValueError("PCIe IPC requires pull mode without sparse offload")
        return object.__new__(cls)

    def _create_worker(self, vllm_config, kv_cache_config):
        return PcieWorker(vllm_config, str(self.engine_id), kv_cache_config)

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            if self.connector_worker is not None:
                self.connector_worker.engine.close()
