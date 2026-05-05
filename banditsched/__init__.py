"""BANDITSCHED: Contextual Bandits for Data Scheduling in Reasoning RL."""

from banditsched.bandit import ThompsonSamplingBandit
from banditsched.context import ContextBuilder
from banditsched.reward import CompositeReward
from banditsched.frontier import FrontierProber
from banditsched.scheduler import BanditScheduler

__version__ = "0.1.0"

__all__ = [
    "ThompsonSamplingBandit",
    "ContextBuilder",
    "CompositeReward",
    "FrontierProber",
    "BanditScheduler",
]