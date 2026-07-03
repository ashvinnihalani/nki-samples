"""GLM-5.2 MoE inference reimplemented with NKI kernels.

See ``README.md`` for the architecture walkthrough and component->kernel map.

Typical use::

    from contributed.glm5_moe import Glm5Config, build_engine
    engine, weights = build_engine(Glm5Config())
    tokens = engine.generate([7, 42, 3, 19], max_new_tokens=8)
"""

from .config import Glm5Config, tiny_config
from .model import Glm5Engine, build_engine

__all__ = ["Glm5Config", "tiny_config", "Glm5Engine", "build_engine"]
