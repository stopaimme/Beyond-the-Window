"""Read legacy memory names without changing tensor values or training state.

New checkpoints use ``state_memory`` and ``bounded_relative``. This is a naming
migration only: shape, architecture, recache and optimizer validation still apply.
"""

from collections import OrderedDict
from collections.abc import Mapping


def normalize_memory_checkpoint(value):
    """Copy mappings, preserving tensor objects and OrderedDict module metadata.

Reject ambiguous old/new key collisions instead of choosing one set of weights.
Unknown layout tags remain untouched, so normal model validation rejects them.
"""
    if not isinstance(value, Mapping):
        return value
    result = OrderedDict() if isinstance(value, OrderedDict) or hasattr(value, '_metadata') else {}
    for key, item in value.items():
        target = key
        if isinstance(key, str):
            target = '.'.join('state_memory' if part == 'query_memory_encoder' else part
                              for part in key.split('.'))
        if target in result:
            raise ValueError(f'Ambiguous legacy and current checkpoint keys: {target}')
        if key == 'attention_layout' and isinstance(item, Mapping):
            item = dict(item)
            if item.get('rope_mode') == 'echo_relative':
                item['rope_mode'] = 'bounded_relative'
        result[target] = normalize_memory_checkpoint(item)
    if hasattr(value, '_metadata'):
        result._metadata = normalize_memory_checkpoint(value._metadata)
    return result
