# Physical shape contract shared by the model and metadata builder.
def physical_query_heads(local_heads: int) -> int:
    # Only the TP8 8-head path is opted in. Other topologies keep their
    # existing 64-head compatibility kernel.
    return 16 if local_heads == 8 else 64
