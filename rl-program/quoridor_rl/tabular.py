"""Tabular Q-function: a dict {state key: array of Q-values, one per action}.

Meant for the small 5x5 board (2 walls each), where the number of reachable positions is small
enough to store a value for every (state, action) pair. A baseline for function approximation.

    from quoridor_rl import QuoridorEnv, TabularQAgent

    env = QuoridorEnv(opponent='random', board_size=5, include_distances=False)
    agent = TabularQAgent(board_size=5, epsilon=0.1)

    obs, info = env.reset()
    action = agent.act(obs, info['action_mask'])          # epsilon-greedy over legal actions
    next_obs, reward, terminated, truncated, info = env.step(action)

    q = agent.row(obs)                                    # this state's Q-values, editable in place
    target = reward if terminated else reward + gamma * agent.best_value(next_obs, info['action_mask'])
    q[action] += alpha * (target - q[action])             # your learning rule goes here

    agent.save('tabular_q')                               # -> checkpoints/tabular_q.qtable
    agent = TabularQAgent.load('tabular_q')               # shows up in the GUI on the 5x5 board

The state key (:func:`observation_key`) is the position in the canonical frame (you to move, heading
for row 0), so one table plays both colors, just like the networks.

Mirror symmetry (``mirror=True``, the default): a position and its left-right mirror image are the
same situation with left and right swapped, so they share ONE table entry. Whatever is learned in one
is automatically known in the other (with the actions mirrored), and ``num_states`` counts each
mirror pair once. Positions that are their own mirror image (e.g. the start) are stored as usual.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

from .encoding import mirror_observation, mirror_permutation, num_actions, observation_key
from .rules import default_num_walls

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / 'checkpoints'
TABLE_SUFFIX = '.qtable'


def table_path(run_name: Union[str, Path]) -> Path:
    """'tabular_q' -> checkpoints/tabular_q.qtable. Existing paths are returned as they are."""
    p = Path(run_name)
    if p.suffix == TABLE_SUFFIX or p.exists():
        return p
    return CHECKPOINT_DIR / (str(run_name) + TABLE_SUFFIX)


class _MirroredRow:
    """A table row seen through the mirror: index a reads / writes the stored entry perm[a].
    Supports what the update needs: ``q[a]``, ``q[a] = x`` and ``q[a] += x``."""

    def __init__(self, stored: np.ndarray, perm: np.ndarray):
        self.stored, self.perm = stored, perm

    def __getitem__(self, a):
        return self.stored[self.perm[a]]

    def __setitem__(self, a, value):
        self.stored[self.perm[a]] = value

    def __len__(self):
        return len(self.stored)

    def __array__(self, dtype=None, copy=None):
        out = self.stored[self.perm]
        return out if dtype is None else out.astype(dtype)


class TabularQAgent:
    """Agent with a Q-table. ``act(obs, mask)`` like every other agent.

    board_size: the board the table is for (5 by default); stored in the checkpoint, the GUI only
                offers the agent on that board.
    epsilon:    probability of a random legal action in ``act`` (exploration); 0 = greedy.
    initial_q:  value of state-action pairs never updated (optimistic values > 0 explore more).
    mirror:     store a position and its left-right mirror image as one entry (see module docstring).
    """
    include_distances = False  # the key ignores the distance features, so they are not needed

    def __init__(self, board_size: int = 5, num_walls: Optional[int] = None, epsilon: float = 0.0,
                 initial_q: float = 0.0, seed: Optional[int] = None, mirror: bool = True):
        self.board_size = board_size
        self.mirror = mirror
        self._perm = mirror_permutation(board_size)
        self.num_walls = default_num_walls(board_size) if num_walls is None else num_walls
        self.n_actions = num_actions(board_size)
        self.epsilon = epsilon
        self.initial_q = initial_q
        self.rng = np.random.default_rng(seed)
        self.q: Dict[bytes, np.ndarray] = {}

    # ------------------------------------------------------------------ table access
    def lookup(self, obs: np.ndarray):
        """(table key, mirrored). With mirror=True the key is the smaller of the keys of the position
        and of its mirror image, so both share one entry; ``mirrored`` says the entry is stored in
        the mirror image's frame (action a of this position is entry perm[a])."""
        k = observation_key(obs)
        if not self.mirror:
            return k, False
        km = observation_key(mirror_observation(obs))
        return (km, True) if km < k else (k, False)

    def key(self, obs: np.ndarray) -> bytes:
        """Hashable table key of an observation (shared with its mirror image if mirror=True)."""
        return self.lookup(obs)[0]

    def values(self, obs: np.ndarray) -> np.ndarray:
        """Q-values of every action in this state (read only; unseen states give ``initial_q``)."""
        k, mirrored = self.lookup(obs)
        row = self.q.get(k)
        if row is None:
            return np.full(self.n_actions, self.initial_q, dtype=np.float32)
        return row[self._perm] if mirrored else row

    def knows(self, obs: np.ndarray) -> bool:
        """True if this position (or its mirror image) has an entry in the table."""
        return self.key(obs) in self.q

    def row(self, obs: np.ndarray):
        """This state's Q-values, created if needed. Change them in place to update the table:
        ``q = agent.row(obs); q[action] += alpha * (target - q[action])``.
        (For a mirrored entry this is a small view object that swaps left and right for you.)"""
        k, mirrored = self.lookup(obs)
        row = self.q.get(k)
        if row is None:
            row = self.q[k] = np.full(self.n_actions, self.initial_q, dtype=np.float32)
        return _MirroredRow(row, self._perm) if mirrored else row

    def best_value(self, obs: np.ndarray, mask: np.ndarray) -> float:
        """max over legal actions of Q(obs, a): the Q-learning bootstrap. 0 if nothing is legal
        (game over, or an observation of the player who is not to move)."""
        if not mask.any():
            return 0.0
        return float(self.values(obs)[mask].max())

    def greedy_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Legal action with the highest Q-value; ties are broken at random (matters early on,
        when most values are still equal)."""
        legal = np.flatnonzero(mask)
        q = self.values(obs)[legal]
        best = legal[q == q.max()]
        return int(best[0] if len(best) == 1 else self.rng.choice(best))

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        if self.epsilon and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        return self.greedy_action(obs, mask)

    @property
    def num_states(self) -> int:
        """Number of table entries (states updated at least once). With mirror=True a position and
        its mirror image count as one."""
        return len(self.q)

    # ------------------------------------------------------------------ checkpoints
    def save(self, run_name: Union[str, Path] = 'tabular_q', **extra) -> Path:
        """Save to checkpoints/<run_name>.qtable. ``extra`` (episode, stats, ...) is stored too."""
        path = table_path(run_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {'kind': 'tabular_q', 'board_size': self.board_size, 'num_walls': self.num_walls,
                'initial_q': self.initial_q, 'mirror': self.mirror, 'q': self.q, 'extra': extra}
        with open(path, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, run_name: Union[str, Path], epsilon: float = 0.0, seed: Optional[int] = None) -> 'TabularQAgent':
        """Load a saved table (greedy by default). ``agent.extra`` holds what was passed to save()."""
        with open(table_path(run_name), 'rb') as f:
            data = pickle.load(f)
        agent = cls(board_size=data['board_size'], num_walls=data['num_walls'], epsilon=epsilon,
                    initial_q=data.get('initial_q', 0.0), seed=seed,
                    mirror=data.get('mirror', False))  # tables saved before mirroring existed: off
        agent.q = data['q']
        agent.extra = data.get('extra', {})
        return agent


def read_table_info(path: Union[str, Path]) -> dict:
    """Board size etc. of a saved table, without building the agent."""
    with open(table_path(path), 'rb') as f:
        data = pickle.load(f)
    return {'kind': 'tabular', 'board_size': data['board_size'], 'num_walls': data['num_walls'],
            'model_name': 'tabular_q', 'states': len(data['q']), 'mirror': data.get('mirror', False)}
