"""State / action encodings for neural networks and tabular methods.

Everything here is expressed from the point of view of the player to move ("canonical" frame):
the board is flipped vertically for player 1, so the network always sees *itself* starting at
the bottom and heading for row 0. One network can therefore play both sides.

Every function works for any board size N (9 standard, 5 small); the size is taken from the
GameState, or inferred from the length of an observation / mask. The module constants
(``NUM_ACTIONS``, ``OBS_SIZE``, ``OBS_SLICES``, ...) are the values for the standard 9x9 board;
use ``num_actions(size)``, ``obs_size(include_distances, size)`` and ``obs_slices(size)`` for others.

Action space (``num_actions(N) = 12 + 2*(N-1)^2``: 140 on 9x9, 44 on 5x5), canonical frame:

====================  =========================================================
index                 meaning
====================  =========================================================
0..11                 pawn move by ``MOVE_OFFSETS[index]`` = (d_row, d_col)
12 ..                 horizontal wall at (i, j), index = 12 + i*(N-1) + j
12 + (N-1)^2 ..       vertical wall at (i, j),   index = 12 + (N-1)^2 + i*(N-1) + j
====================  =========================================================

Observation vector (``obs_size``: 294 / 292 on 9x9, 86 / 84 on 5x5), canonical frame:

====================  =========================================================
part                  content
====================  =========================================================
my_pawn               my pawn, one-hot N x N
opp_pawn              opponent pawn, one-hot N x N
h_walls               horizontal walls (N-1) x (N-1) (1 = wall)
v_walls               vertical walls (N-1) x (N-1)
walls_left            my / opponent walls left, divided by the board's wall count (10 or 2)
distances             my / opponent shortest path length / DIST_SCALE (optional)
====================  =========================================================
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np

from .rules import (BOARD_SIZE, UNREACHABLE, Action, GameState, PawnMove, WallPlacement,
                    default_num_walls, distance_map, legal_pawn_moves, legal_walls)

# ----------------------------- action space ----------------------------- #
MOVE_OFFSETS = (
    (-1, 0), (1, 0), (0, -1), (0, 1),      # 0-3  single step: forward, back, left, right
    (-2, 0), (2, 0), (0, -2), (0, 2),      # 4-7  straight jump over the opponent
    (-1, -1), (-1, 1), (1, -1), (1, 1),    # 8-11 diagonal jump around the opponent
)
NUM_MOVE_ACTIONS = len(MOVE_OFFSETS)
H_WALL_START = NUM_MOVE_ACTIONS  # the same for every board size
_OFFSET_INDEX = {o: i for i, o in enumerate(MOVE_OFFSETS)}


def num_actions(size: int = BOARD_SIZE) -> int:
    """Length of the action space: 140 on 9x9, 44 on 5x5."""
    return NUM_MOVE_ACTIONS + 2 * (size - 1) ** 2


def v_wall_start(size: int = BOARD_SIZE) -> int:
    """First vertical-wall index: 76 on 9x9, 28 on 5x5."""
    return H_WALL_START + (size - 1) ** 2


@lru_cache(maxsize=None)
def size_from_num_actions(n: int) -> int:
    """Board size from the length of an action mask / Q-value vector (140 -> 9, 44 -> 5)."""
    for size in range(2, 30):
        if num_actions(size) == n:
            return size
    raise ValueError('No board size has %i actions' % n)


# ----------------------------- observation ----------------------------- #
DIST_SCALE = 20.0
NUM_PLANES = 8


@lru_cache(maxsize=None)
def obs_slices(size: int = BOARD_SIZE) -> Dict[str, slice]:
    """Where each part of the observation vector lives, for a board size."""
    cells, walls = size * size, (size - 1) ** 2
    parts = (('my_pawn', cells), ('opp_pawn', cells), ('h_walls', walls), ('v_walls', walls),
             ('walls_left', 2), ('distances', 2))
    out, start = {}, 0
    for name, length in parts:
        out[name] = slice(start, start + length)
        start += length
    return out


def obs_size(include_distances: bool = True, size: int = BOARD_SIZE) -> int:
    """Observation length: 294 / 292 on 9x9, 86 / 84 on 5x5 (with / without the 2 distances)."""
    s = obs_slices(size)
    return s['distances'].stop if include_distances else s['walls_left'].stop


@lru_cache(maxsize=None)
def size_from_obs(length: int) -> Tuple[int, bool]:
    """(board size, include_distances) from the length of an observation vector."""
    for size in range(2, 30):
        for dist in (True, False):
            if obs_size(dist, size) == length:
                return size, dist
    raise ValueError('No board size has observations of length %i' % length)


# 9x9 constants (the standard board), kept for convenience and backwards compatibility
NUM_WALL_CELLS = (BOARD_SIZE - 1) ** 2
V_WALL_START = v_wall_start(BOARD_SIZE)       # 76
NUM_ACTIONS = num_actions(BOARD_SIZE)         # 140
OBS_SLICES = obs_slices(BOARD_SIZE)
OBS_SIZE = obs_size(True, BOARD_SIZE)         # 294
OBS_SIZE_NO_DIST = obs_size(False, BOARD_SIZE)  # 292


# ----------------------------- canonical frame ----------------------------- #
def flip_cell(cell, size: int = BOARD_SIZE):
    """Vertical flip of a board cell (row, col) -> (N-1-row, col). It is its own inverse."""
    return size - 1 - cell[0], cell[1]


def canonical_state(state: GameState, player: Optional[int] = None) -> GameState:
    """Return the state seen from ``player`` (default: player to move): that player becomes
    player 0, the board is flipped vertically if needed. Applying it twice gives back the original."""
    p = state.current_player if player is None else player
    if p == 0:
        return state
    n = state.size
    return GameState(
        pawns=(flip_cell(state.pawns[1], n), flip_cell(state.pawns[0], n)),
        walls_left=(state.walls_left[1], state.walls_left[0]),
        h_walls=np.ascontiguousarray(state.h_walls[::-1]),
        v_walls=np.ascontiguousarray(state.v_walls[::-1]),
        current_player=1 - state.current_player,
        turn=state.turn,
    )


# ----------------------------- actions ----------------------------- #
def action_to_index(state: GameState, action: Action) -> int:
    """Absolute action of the player to move -> canonical action index."""
    flip = state.current_player == 1
    if isinstance(action, PawnMove):
        r, c = state.pawns[state.current_player]
        dr, dc = action.row - r, action.col - c
        return _OFFSET_INDEX[(-dr if flip else dr, dc)]
    grid = state.size - 1
    i = grid - 1 - action.row if flip else action.row
    return (H_WALL_START if action.horizontal else v_wall_start(state.size)) + i * grid + action.col


def index_to_action(state: GameState, index: int) -> Action:
    """Canonical action index of the player to move -> absolute action."""
    index = int(index)
    flip = state.current_player == 1
    if index < NUM_MOVE_ACTIONS:
        dr, dc = MOVE_OFFSETS[index]
        r, c = state.pawns[state.current_player]
        return PawnMove(r - dr if flip else r + dr, c + dc)
    grid, v_start = state.size - 1, v_wall_start(state.size)
    horizontal = index < v_start
    i, j = divmod(index - (H_WALL_START if horizontal else v_start), grid)
    return WallPlacement(grid - 1 - i if flip else i, j, horizontal)


def action_mask(state: GameState) -> np.ndarray:
    """(num_actions,) bool array, True = legal for the player to move (canonical indices)."""
    mask = np.zeros(num_actions(state.size), dtype=bool)
    if state.is_terminal:
        return mask
    cs = canonical_state(state)
    r, c = cs.pawns[0]
    for nr, nc in legal_pawn_moves(cs, 0):
        mask[_OFFSET_INDEX[(nr - r, nc - c)]] = True
    h, v = legal_walls(cs, 0)
    v_start = v_wall_start(state.size)
    mask[H_WALL_START:v_start] = h.ravel()
    mask[v_start:] = v.ravel()
    return mask


def describe_action(index: int, size: int = BOARD_SIZE) -> str:
    """Human readable description of a canonical action index."""
    index = int(index)
    if index < NUM_MOVE_ACTIONS:
        names = ['forward', 'back', 'left', 'right', 'jump forward', 'jump back', 'jump left',
                 'jump right', 'diag fwd-left', 'diag fwd-right', 'diag back-left', 'diag back-right']
        return 'move %s %s' % (names[index], MOVE_OFFSETS[index])
    v_start = v_wall_start(size)
    horizontal = index < v_start
    i, j = divmod(index - (H_WALL_START if horizontal else v_start), size - 1)
    return '%s wall at (%i, %i)' % ('horizontal' if horizontal else 'vertical', i, j)


# ----------------------------- observations ----------------------------- #
def encode_observation(state: GameState, player: Optional[int] = None,
                       include_distances: bool = True) -> np.ndarray:
    """Flat float32 vector for an MLP, from ``player``'s view (default: player to move)."""
    cs = canonical_state(state, player)
    n = cs.size
    sl = obs_slices(n)
    obs = np.zeros(obs_size(include_distances, n), dtype=np.float32)
    (mr, mc), (orow, oc) = cs.pawns
    obs[sl['my_pawn'].start + mr * n + mc] = 1.0
    obs[sl['opp_pawn'].start + orow * n + oc] = 1.0
    obs[sl['h_walls']] = cs.h_walls.ravel()
    obs[sl['v_walls']] = cs.v_walls.ravel()
    obs[sl['walls_left']] = np.array(cs.walls_left, dtype=np.float32) / default_num_walls(n)
    if include_distances:
        d0 = distance_map(cs, 0)[mr, mc]
        d1 = distance_map(cs, 1)[orow, oc]
        obs[sl['distances']] = (d0 / DIST_SCALE, d1 / DIST_SCALE)
    return obs


def encode_planes(state: GameState, player: Optional[int] = None) -> np.ndarray:
    """(8, N, N) float32 planes for a CNN (for later experiments), canonical frame:
    my pawn, opp pawn, h walls, v walls (padded to N x N), my walls left, opp walls left,
    my distance-to-goal map, opp distance-to-goal map (both / DIST_SCALE, unreachable = 0)."""
    cs = canonical_state(state, player)
    n = cs.size
    planes = np.zeros((NUM_PLANES, n, n), dtype=np.float32)
    planes[0][cs.pawns[0]] = 1.0
    planes[1][cs.pawns[1]] = 1.0
    planes[2, :n - 1, :n - 1] = cs.h_walls
    planes[3, :n - 1, :n - 1] = cs.v_walls
    planes[4] = cs.walls_left[0] / default_num_walls(n)
    planes[5] = cs.walls_left[1] / default_num_walls(n)
    for k, q in ((6, 0), (7, 1)):
        d = distance_map(cs, q).astype(np.float32)
        planes[k] = np.where(d >= UNREACHABLE, 0.0, d / DIST_SCALE)
    return planes


def observation_to_state(obs: np.ndarray) -> GameState:
    """Inverse of :func:`encode_observation`: the canonical GameState (you = player 0, to move).
    The board size is inferred from the observation length.
    Useful for debugging and for rule-based agents that only receive observations."""
    obs = np.asarray(obs)
    n, _ = size_from_obs(obs.shape[-1])
    sl = obs_slices(n)
    me = divmod(int(np.argmax(obs[sl['my_pawn']])), n)
    opp = divmod(int(np.argmax(obs[sl['opp_pawn']])), n)
    walls = np.rint(obs[sl['walls_left']] * default_num_walls(n)).astype(int)
    return GameState(
        pawns=(me, opp),
        walls_left=(int(walls[0]), int(walls[1])),
        h_walls=obs[sl['h_walls']].reshape(n - 1, n - 1) > 0.5,
        v_walls=obs[sl['v_walls']].reshape(n - 1, n - 1) > 0.5,
        current_player=0,
    )


def observation_key(obs: np.ndarray) -> bytes:
    """Compact, hashable key of an observation, for tabular methods (Q-table = dict key -> values).

    Two observations get the same key exactly when they describe the same position (canonical
    frame: pawns, walls on the board, walls left). The optional distance features are ignored since
    they follow from the position. 8 bytes on 5x5, 20 bytes on 9x9.
    """
    obs = np.asarray(obs)
    n, _ = size_from_obs(obs.shape[-1])
    sl = obs_slices(n)
    me = int(np.argmax(obs[sl['my_pawn']]))
    opp = int(np.argmax(obs[sl['opp_pawn']]))
    walls_left = np.rint(obs[sl['walls_left']] * default_num_walls(n)).astype(np.uint8)
    wall_bits = np.packbits(obs[sl['h_walls'].start:sl['v_walls'].stop] > 0.5)
    return bytes((me, opp, int(walls_left[0]), int(walls_left[1]))) + wall_bits.tobytes()


# ----------------------------- left/right mirror (data augmentation) ----------------------------- #
@lru_cache(maxsize=None)
def mirror_permutation(size: int = BOARD_SIZE) -> np.ndarray:
    """mirrored index of action a = mirror_permutation(size)[a] (self-inverse)."""
    grid = size - 1
    perm = np.zeros(num_actions(size), dtype=np.int64)
    for i, (dr, dc) in enumerate(MOVE_OFFSETS):
        perm[i] = _OFFSET_INDEX[(dr, -dc)]
    for start in (H_WALL_START, v_wall_start(size)):
        for i in range(grid):
            for j in range(grid):
                perm[start + i * grid + j] = start + i * grid + (grid - 1 - j)
    perm.setflags(write=False)
    return perm


MIRROR_ACTION_PERM = mirror_permutation(BOARD_SIZE)  # 9x9


def mirror_action(index, size: int = BOARD_SIZE):
    """Action index in the left-right mirrored position. Works on ints and int arrays."""
    return mirror_permutation(size)[index]


def mirror_action_vector(values: np.ndarray) -> np.ndarray:
    """Mirror anything indexed by action on its last axis (mask, Q-values, policy, ...)."""
    return values[..., mirror_permutation(size_from_num_actions(values.shape[-1]))]


def mirror_observation(obs: np.ndarray) -> np.ndarray:
    """Left-right mirror of an observation vector (or a batch, last axis = features)."""
    out = np.array(obs, copy=True)
    n, _ = size_from_obs(out.shape[-1])
    sl = obs_slices(n)
    for key, size in (('my_pawn', n), ('opp_pawn', n), ('h_walls', n - 1), ('v_walls', n - 1)):
        s = sl[key]
        block = out[..., s].reshape(out.shape[:-1] + (size, size))
        out[..., s] = block[..., ::-1].reshape(out.shape[:-1] + (size * size,))
    return out
