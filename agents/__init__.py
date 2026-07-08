# Agents package initialization
from .base import Agent, MAX_REWARDS
from .oracle import Oracle
from .random_agent import RandomAgent
from .q_learning import QLearning, ContinuousQLearning
from .r_learning import ContinuousRLearning, RLearning
from .smart_r import SMART, RelaxedSMART
from .harmonic_r import Harmonic, WeightedHarmonic
from .bandits import MAB, ContinuesMAB, UCB, ContinuosUCB

__all__ = [
    'Agent', 'MAX_REWARDS',
    'Oracle',
    'RandomAgent',
    'QLearning', 'ContinuousQLearning',
    'RLearning', 'ContinuousRLearning',
    'SMART', 'RelaxedSMART',
    'Harmonic', 'WeightedHarmonic',
    'MAB', 'ContinuesMAB', 'UCB', 'ContinuosUCB',
]

# Deep agents need torch; keep the tabular family importable without it
try:
    from .deep_q_wrapper import DeepQWrapper
    from .ppo import PPO, RsmartPPO, SmartPPO, HarmonicPPO, RolloutBuffer
    __all__ += ['DeepQWrapper', 'PPO', 'RsmartPPO', 'SmartPPO', 'HarmonicPPO', 'RolloutBuffer']
except ImportError:  # torch not installed
    pass
