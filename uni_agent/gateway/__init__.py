"""Wire adapters are also usable outside Ray workers."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gateway import GatewayActor
    from .manager import GatewayManager

__all__ = ["GatewayActor", "GatewayManager"]


def __getattr__(name):
    if name == "GatewayActor":
        from .gateway import GatewayActor

        return GatewayActor
    if name == "GatewayManager":
        from .manager import GatewayManager

        return GatewayManager
    raise AttributeError(name)
