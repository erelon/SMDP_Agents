"""The DEEP study's Kinova whack-a-mole, exposed to the tabular agents.

This is the SAME environment the deep sweep runs (`Whackamole-v0|whackamole`),
not the synthetic grid in :mod:`examples.envs.whack_a_mole`. The two are
different tasks and must not be pooled:

  whack_a_mole.py   rows x cols grid, holding times computed from grid distance,
                    a `whack_time` parameter.
  this module       the real board: holding times come from a MEASURED Kinova
                    time matrix between box pairs (mean ~2.1 s, range 1.7-3.3),
                    6 boxes, relight timers.

NO ADAPTER IS NEEDED FOR THE SMDP CONTRACT. The packaged env is stock
Gymnasium and already reports the holding time as `info["tau"]` -- exactly what
:mod:`examples.envs.base` requires. The only hook it lacks is `state_of`.

THE OBSERVATION IS ALREADY DISCRETE, which is why a tabular agent can play this
at all: it is `concat(lit_bits, onehot(end_effector_box))`, a 12-dim BINARY
vector for 6 boxes, so the observed state space is exactly 2^6 * 6 = 384. The
deep agents see the same vector as floats. Neither sees the relight timers, so
both work from the same information and the comparison is fair.

The import of `whackamole_gym` is LAZY, inside `build`, so this entry can sit in
the registry on a machine that does not have the package installed.
"""
from __future__ import annotations

from typing import Any, Hashable, List, Optional

import numpy as np


def _make_env_class():
    from whackamole_gym import WhackamoleEnv

    class KinovaWhackAMole(WhackamoleEnv):
        """`WhackamoleEnv` plus the two hooks the tabular runner calls."""

        def state_of(self, obs: Any) -> Hashable:
            """The hashable Markov state: the binary observation as a tuple of ints.

            Rounded to int rather than used as floats, so that two bit-identical
            board states cannot land in different Q-table rows through float
            formatting."""
            return tuple(int(round(float(v))) for v in np.asarray(obs).ravel())

        def get_available_actions(self, state: Hashable) -> List[int]:
            """Every box is always a legal target -- the arm may move anywhere,
            including to the box it is already at."""
            return list(range(self.action_space.n))

        def secret(self) -> None:
            """No closed-form optimal policy: the relight timers are hidden state,
            so the task is not solvable analytically from the observation."""
            return None

    return KinovaWhackAMole


def build(config_path: Optional[str] = None, max_decisions: int = 1_000_000, **kwargs):
    """Construct the env with the DEEP STUDY's caps.

    `max_decisions` defaults to 1e6, NOT the raw env's 200. That default is a
    trap for this comparison: a decision-capped episode makes the return equal
    the hit COUNT, so elapsed time cannot affect it and an agent that crosses
    the whole board scores the same as one that picks the nearest lit box --
    exactly the quantity these algorithms exist to optimise (see TimeBudget in
    apo/envs/whackamole_env.py). The deep study caps on TIME instead (900 s
    train, 300 s eval); the caller applies that, since it is a property of the
    training protocol rather than of the env.
    """
    cls = _make_env_class()
    if config_path is None:
        import os
        import whackamole_gym
        pkg = os.path.dirname(os.path.dirname(os.path.abspath(whackamole_gym.__file__)))
        config_path = os.path.join(pkg, "config.example.yaml")
    return cls(config_path=config_path, max_decisions=max_decisions, **kwargs)


#: Observed state count, for sanity checks and for reporting table coverage.
N_STATES = 2 ** 6 * 6
