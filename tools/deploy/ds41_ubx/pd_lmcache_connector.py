"""Use a separate cache shard for every Prefill context-parallel worker."""

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector


class PDLMCacheMPConnector(LMCacheMPConnector):
    # The Ascend MultiConnector uses this opt-in to give secondary stores the
    # real blocks even on a cold miss. Validate this path before enabling it.
    requires_full_blocks_on_update_after_alloc = True

    def __init__(self, vllm_config, role, kv_cache_config):
        parallel = vllm_config.parallel_config
        if (parallel.tensor_parallel_size, parallel.prefill_context_parallel_size,
                parallel.decode_context_parallel_size, parallel.world_size) != (1, 4, 1, 4):
            raise ValueError("LMCache must enumerate the four UBX Prefill shards as distinct ranks")
        super().__init__(vllm_config, role, kv_cache_config)

    def set_xfer_handshake_metadata_pp_aware(self, metadata) -> None:
        """Ignore the Mooncake handshake broadcast by MultiConnector.

        LMCache registers its Prefill workers directly with its local server.
        """
