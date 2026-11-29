"""Edge-AI: Zero-lag on-device lightweight LLM + ReAct agent."""

__version__ = "0.1.0"

from edge_ai.agent import AgentResult, EdgeAgent
from edge_ai.config import AgentConfig
from edge_ai.hardware import DeviceProfile, ModelRecommendation, detect_device, recommend_model

__all__ = [
    "AgentConfig",
    "AgentResult",
    "DeviceProfile",
    "EdgeAgent",
    "ModelRecommendation",
    "__version__",
    "detect_device",
    "recommend_model",
]
