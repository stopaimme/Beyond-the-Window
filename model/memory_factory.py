"""Construct the direct recurrent memory used by the released paper recipes."""

from types import SimpleNamespace


def get_memory_type(memory_kwargs) -> str:
    if memory_kwargs is None:
        return "direct"
    if isinstance(memory_kwargs, dict):
        return str(memory_kwargs.get("type", "direct"))
    return str(getattr(memory_kwargs, "type", "direct"))


def build_memory_encoder(memory_kwargs):
    """Build direct memory; reject removed experimental backends explicitly."""
    mem_type = get_memory_type(memory_kwargs)
    if mem_type != "direct":
        raise ValueError(f"Unsupported memory type '{mem_type}'; released recipes use 'direct'")
    cfg = SimpleNamespace(**memory_kwargs) if isinstance(memory_kwargs, dict) else memory_kwargs
    if cfg is not None and getattr(cfg, 'use_sink_memory', False):
        raise ValueError('Learned sink memory is not part of the released method')
    from model.direct_memory import DirectMemory
    return DirectMemory(cfg)
