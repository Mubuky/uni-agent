"""Session domain for the gateway: per-session state and model codec.

The gateway is a thin HTTP layer; this package holds the session-side logic it
serves: trajectory buffering and message encoding/decoding.
``SessionHandle`` / ``Trajectory`` are consumed by framework runners, while
``InternalGenerationRequest`` is the adapter-to-session request boundary.
"""

from typing import TYPE_CHECKING

from .types import AgentContext, InternalGenerationRequest, SessionHandle, Trajectory

if TYPE_CHECKING:
    from .codec import MessageCodec
    from .session import GatewaySession, TrajectoryBuffer

__all__ = [
    "AgentContext",
    "InternalGenerationRequest",
    "GatewaySession",
    "MessageCodec",
    "SessionHandle",
    "Trajectory",
    "TrajectoryBuffer",
]


def __getattr__(name):
    if name == "MessageCodec":
        from .codec import MessageCodec

        return MessageCodec
    if name in {"GatewaySession", "TrajectoryBuffer"}:
        from . import session

        return getattr(session, name)
    raise AttributeError(name)
