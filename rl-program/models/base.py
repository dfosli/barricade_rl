"""Model registry, base class, agent wrapper and checkpoints.

Adding a model = one new file in this folder (see ``_template.py``):

    from .base import QuoridorModel, register_model

    @register_model('my_model')
    class MyModel(QuoridorModel):
        def __init__(self, hidden=128):
            super().__init__()
            ...
        def forward(self, obs):          # (B, self.obs_size) -> (B, self.n_actions)
            ...

It is found automatically; then ``python rl-program/train.py --model my_model`` trains it and
every saved checkpoint shows up as a player in the game menu (on the board size it was trained for).

Board size: ``create_model(name, board_size=5)`` builds the model for the 5x5 board. Inside the
model, ``self.board_size``, ``self.obs_size`` and ``self.n_actions`` already have the right values
when ``__init__`` runs (after ``super().__init__()``), so the same model file works on every size.
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Dict, List, Optional, Type, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quoridor_rl import BOARD_SIZE, masked_fill, num_actions, obs_size, obs_slices, size_from_obs
from quoridor_rl.tabular import TABLE_SUFFIX, TabularQAgent, read_table_info

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / 'checkpoints'

_REGISTRY: Dict[str, Type['QuoridorModel']] = {}
_BUILD_BOARD_SIZE: Optional[int] = None  # set by create_model while a model is being constructed


# --------------------------------------------------------------------------- registry
def register_model(name: Optional[str] = None):
    """Class decorator: makes the model selectable by ``name`` (default: lower-case class name)."""
    def decorator(cls):
        key = name or cls.__name__.lower()
        if key in _REGISTRY and _REGISTRY[key].__qualname__ != cls.__qualname__:
            raise ValueError('Model name %r is already used by %s' % (key, _REGISTRY[key].__name__))
        cls.model_name = key
        _REGISTRY[key] = cls
        return cls
    return decorator


def available_models() -> List[str]:
    return sorted(_REGISTRY)


def get_model_class(name: str) -> Type['QuoridorModel']:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError('Unknown model %r. Available: %s' % (name, ', '.join(available_models()))) from None


def create_model(name: str, board_size: Optional[int] = None, **kwargs) -> 'QuoridorModel':
    """Build a registered model for ``board_size`` (default 9). Its full constructor arguments
    (defaults included) are stored in ``model.config`` so a checkpoint rebuilds exactly the same
    network even if defaults change later."""
    global _BUILD_BOARD_SIZE
    cls = get_model_class(name)
    _BUILD_BOARD_SIZE = board_size
    try:
        model = cls(**kwargs)
    finally:
        _BUILD_BOARD_SIZE = None
    sig = inspect.signature(cls.__init__)
    bound = sig.bind(None, **kwargs)  # None stands in for self
    bound.apply_defaults()
    config = {}
    for key, value in list(bound.arguments.items())[1:]:
        if sig.parameters[key].kind is inspect.Parameter.VAR_KEYWORD:
            config.update(value)
        else:
            config[key] = value
    model.config = config
    return model


# --------------------------------------------------------------------------- base class
class QuoridorModel(nn.Module):
    """Base class for all models.

    Contract:
      * ``forward(obs)`` takes a float tensor (B, self.obs_size) from ``encode_observation``.
      * ``action_values(obs)`` must return (B, self.n_actions) scores used to pick actions (Q-values
        or logits). By default it is ``forward``; override it if forward returns more (e.g. (logits, value)).
      * ``include_distances``: which observation format the model expects (with / without the 2 distances).
      * ``board_size``: 9 or 5, chosen with ``create_model(..., board_size=5)``.
        obs_size / n_actions: 294 / 140 on 9x9, 86 / 44 on 5x5.
    """
    model_name: str = None
    description: str = ''
    include_distances: bool = True
    board_size: int = BOARD_SIZE

    def __init__(self):
        super().__init__()
        self.config: dict = {}
        if _BUILD_BOARD_SIZE is not None:
            self.board_size = _BUILD_BOARD_SIZE

    @property
    def obs_size(self) -> int:
        return obs_size(self.include_distances, self.board_size)

    @property
    def n_actions(self) -> int:
        return num_actions(self.board_size)

    def action_values(self, obs: torch.Tensor) -> torch.Tensor:
        return self(obs)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def vector_to_planes(obs: torch.Tensor) -> torch.Tensor:
    """(B, obs_size) observation -> (B, C, N, N) planes for convolutional models (N = board size).

    Channels: my pawn, opp pawn, h walls, v walls ((N-1)x(N-1) padded to NxN), then one constant
    plane per scalar (walls left x2, and distances x2 if present). C = 6 or 8.
    """
    b = obs.shape[0]
    n, _ = size_from_obs(obs.shape[1])
    sl = obs_slices(n)
    me = obs[:, sl['my_pawn']].view(b, n, n)
    opp = obs[:, sl['opp_pawn']].view(b, n, n)
    h = F.pad(obs[:, sl['h_walls']].view(b, n - 1, n - 1), (0, 1, 0, 1))
    v = F.pad(obs[:, sl['v_walls']].view(b, n - 1, n - 1), (0, 1, 0, 1))
    scalars = obs[:, sl['walls_left'].start:]
    planes = scalars[:, :, None, None].expand(b, scalars.shape[1], n, n)
    return torch.cat([torch.stack([me, opp, h, v], dim=1), planes], dim=1)


# --------------------------------------------------------------------------- agent
class TorchAgent:
    """Agent (act(obs, mask) -> int) around a model.

    mode='greedy': masked argmax (DQN / evaluation); mode='sample': sample from masked softmax.
    epsilon: probability of a random legal action (exploration).
    """

    def __init__(self, net: QuoridorModel, device: str = 'cpu', mode: str = 'greedy', epsilon: float = 0.0,
                 seed: int = None):
        self.net = net
        self.device = device
        self.mode = mode
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    @property
    def include_distances(self) -> bool:
        return getattr(self.net, 'include_distances', True)

    @property
    def board_size(self) -> int:
        return getattr(self.net, 'board_size', BOARD_SIZE)

    @torch.no_grad()
    def values(self, obs: np.ndarray) -> np.ndarray:
        """The network's score of every action (Q-values or logits) for one observation."""
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.net.action_values(x)[0].cpu().numpy()

    @torch.no_grad()
    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        if self.epsilon and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = masked_fill(self.net.action_values(x)[0], mask)
        if self.mode == 'sample':
            return int(torch.distributions.Categorical(logits=out).sample())
        return int(out.argmax())


# --------------------------------------------------------------------------- checkpoints
def checkpoint_path(run_name: Union[str, Path]) -> Path:
    """A run name ('mlp', 'cnn_big') -> checkpoints/<run>.pt (or <run>.qtable if only a Q-table
    with that name exists). Existing paths are returned as-is."""
    p = Path(run_name)
    if p.suffix in ('.pt', TABLE_SUFFIX) or p.exists():
        return p
    pt = CHECKPOINT_DIR / ('%s.pt' % run_name)
    table = CHECKPOINT_DIR / ('%s%s' % (run_name, TABLE_SUFFIX))
    return table if table.exists() and not pt.exists() else pt


def save_checkpoint(model: QuoridorModel, run_name: Optional[str] = None, **extra) -> Path:
    """Save to checkpoints/<run_name>.pt (default run name = model name). ``extra`` is stored too
    (episode, optimizer state, stats, ...)."""
    path = checkpoint_path(run_name or model.model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_name': model.model_name, 'config': model.config, 'board_size': model.board_size,
                'state_dict': model.state_dict(), 'extra': extra}, path)
    return path


def load_checkpoint(run_name: Union[str, Path], device: str = 'cpu'):
    """Returns (model, extra_dict). The model class must still be registered under the same name."""
    data = torch.load(checkpoint_path(run_name), map_location=device, weights_only=False)
    model = create_model(data['model_name'], board_size=data.get('board_size', BOARD_SIZE),
                         **data['config']).to(device)
    model.load_state_dict(data['state_dict'])
    model.eval()
    return model, data.get('extra', {})


def load_model(run_name: Union[str, Path], device: str = 'cpu') -> QuoridorModel:
    return load_checkpoint(run_name, device)[0]


def load_agent(run_name: Union[str, Path], device: str = 'cpu', **agent_kwargs):
    """Checkpoint -> ready-to-play agent (greedy by default): a TorchAgent for .pt files,
    a TabularQAgent for .qtable files."""
    path = checkpoint_path(run_name)
    if path.suffix == TABLE_SUFFIX:
        return TabularQAgent.load(path, **agent_kwargs)
    return TorchAgent(load_model(path, device), device=device, **agent_kwargs)


def list_checkpoints() -> List[Path]:
    """Saved checkpoints (.pt networks and .qtable Q-tables), most recently modified first."""
    if not CHECKPOINT_DIR.exists():
        return []
    paths = list(CHECKPOINT_DIR.glob('*.pt')) + list(CHECKPOINT_DIR.glob('*' + TABLE_SUFFIX))
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)


def checkpoint_info(run_name: Union[str, Path]) -> dict:
    """{'kind': 'torch' | 'tabular', 'board_size': 9 | 5, 'model_name': ...} of a checkpoint.
    Checkpoints saved before board sizes existed are 9x9."""
    path = checkpoint_path(run_name)
    if path.suffix == TABLE_SUFFIX:
        return read_table_info(path)
    data = torch.load(path, map_location='cpu', weights_only=False)
    return {'kind': 'torch', 'board_size': data.get('board_size', BOARD_SIZE),
            'model_name': data['model_name']}
