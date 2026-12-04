"""Training: DQN (deep Q-network) with experience replay and a target network.

    python rl-program/train_dqn.py                           # trains CONFIG['model']
    python rl-program/train_dqn.py --model cnn --run dqn_cnn
    python rl-program/train_dqn.py --run dqn_mlp --resume    # continue from checkpoints/dqn_mlp.pt
    python rl-program/train_dqn.py --list                    # show available models and checkpoints

Idea: Q-learning where the table Q[s][a] is replaced by a neural network that takes the observation
and outputs one Q-value per action. Every move the agent makes is stored in a replay buffer; after
every move, a random batch from the buffer is used for one gradient step towards the Bellman target

    target = r                                              if the game ended (win / loss)
    target = r + gamma * max_a' Q_target(s', a')            otherwise (only legal a')
    loss   = Huber(Q(s, a) - target)

Q_target is a frozen copy of the network, refreshed every `target_update` gradient steps.

Double DQN (CONFIG['double_dqn'] = True) changes only the "max" part of the target:

    a*     = argmax_a' Q_online(s', a')                     the online network CHOOSES the next move
    target = r + gamma * Q_target(s', a*)                   the target network EVALUATES that move
"""
from __future__ import annotations

import argparse
import ast
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from models import (TorchAgent, available_models, checkpoint_info, create_model, get_model_class,
                    list_checkpoints, load_checkpoint, save_checkpoint)
from quoridor_rl import GreedyPathAgent, HeuristicAgent, QuoridorEnv, RandomAgent, evaluate

CONFIG = {
    'model': 'mlp',               # any name from available_models()
    'model_kwargs': {},           # constructor arguments, e.g. {'hidden': (512, 512)}
    'board_size': 9,              # 9 (standard, 10 walls each) or 5 (small, 2 walls each)
    'run_name': 'new_run(with ddqn)_dqn_mlp',        # checkpoint name (default: 'dqn_' + model name) -> checkpoints/<run>.pt
    'episodes': 5000,
    'max_turns': 100,             # a game longer than this is cut off (a draw)
    'distance_reward': 0.05,       # 0 = only win (+1) / loss (-1) rewards
    # --- training opponent ---
    'opponent': 'random',         # 'random' (easiest), 'greedy', 'heuristic' (hardest)
    'opponent_epsilon': 0.3,      # for 'greedy'/'heuristic': fraction of random moves (makes them weaker)
    # --- exploration (epsilon-greedy), decays linearly per episode ---
    'epsilon_start': 1.0,         # first episodes: completely random moves (fills the buffer with variety)
    'epsilon_end': 0.05,          # exploration that is kept for the rest of training
    'epsilon_decay_episodes': 2000,
    # --- DQN ---
    'double_dqn': True,           # True: online net picks the next move, target net values it (less overestimation)
    'gamma': 0.97,               # discount: a win k moves later is worth gamma**k now
    'learning_rate': 1e-4,        # Adam step size
    'buffer_size': 100_000,       # replay buffer capacity (moves); the oldest are overwritten
    'warmup': 5_000,              # moves in the buffer before the first gradient step
    'batch_size': 64,             # moves per gradient step, drawn at random from the buffer
    'train_every': 1,             # one gradient step every `train_every` moves
    'target_update': 2_000,       # copy the network into the target network every N gradient steps
    'grad_clip': 10.0,            # max gradient norm (protects against single huge updates)
    # --- evaluation ---
    'eval_every': 1000,           # episodes
    'eval_games': 100,
    'eval_opponent_epsilon': 0.1,  # random moves of greedy/heuristic in evaluation (0 = same game every time)
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 0,
}


# =========================================================================== replay buffer
class ReplayBuffer:
    """Fixed-size memory of transitions (s, a, r, s', mask of s', terminated).

    Stored as preallocated numpy arrays used as a ring: `pos` is where the next transition goes;
    when the buffer is full, the oldest transition is overwritten. Row i of every array belongs
    to the same transition.
    """

    def __init__(self, capacity: int, obs_size: int, n_actions: int, seed=None):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_size), dtype=np.float32)        # s
        self.actions = np.zeros(capacity, dtype=np.int64)                   # a
        self.rewards = np.zeros(capacity, dtype=np.float32)                 # r
        self.next_obs = np.zeros((capacity, obs_size), dtype=np.float32)   # s'
        self.next_masks = np.zeros((capacity, n_actions), dtype=bool)      # legal actions in s'
        self.terminated = np.zeros(capacity, dtype=bool)                    # game over after this move?
        self.pos = 0    # next row to write
        self.size = 0   # rows filled so far (<= capacity)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action, reward, next_obs, next_mask, terminated):
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.next_masks[i] = next_mask
        self.terminated[i] = terminated
        self.pos = (self.pos + 1) % self.capacity          # wrap around: overwrite the oldest
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: str):
        """`batch_size` random transitions (with replacement) as torch tensors."""
        idx = self.rng.integers(0, self.size, size=batch_size)

        def tensor(array, dtype):
            return torch.as_tensor(array[idx], dtype=dtype, device=device)

        return (tensor(self.obs, torch.float32), tensor(self.actions, torch.long),
                tensor(self.rewards, torch.float32), tensor(self.next_obs, torch.float32),
                tensor(self.next_masks, torch.bool), tensor(self.terminated, torch.bool))


# =========================================================================== the DQN update
def dqn_update(net, target_net, optimizer, batch, gamma: float, grad_clip: float, double_dqn: bool = False):
    """One gradient step on a batch, towards the Bellman target. Returns (loss, mean Q(s,a)).

    double_dqn=False: next value = max_a' Q_target(s', a')                      (standard DQN)
    double_dqn=True:  next value = Q_target(s', argmax_a' Q_online(s', a'))     (Double DQN)
    """
    obs, actions, rewards, next_obs, next_masks, terminated = batch

    # 1. Prediction: Q(s, a) of the online network for the action that was actually played
    q_all = net.action_values(obs)                                   # (B, n_actions)
    q_taken = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)       # (B,)

    # 2. Bellman target, computed with the frozen target network (no gradient flows through it)
    with torch.no_grad():
        next_q_target = target_net.action_values(next_obs)           # (B, n_actions)
        if double_dqn:
            # Double DQN: SELECT the best legal next move with the online network ...
            next_q_online = net.action_values(next_obs).masked_fill(~next_masks, float('-inf'))
            best_action = next_q_online.argmax(dim=1, keepdim=True)  # (B, 1)  a* = argmax_a' Q_online(s', a')
            # ... but take its VALUE from the target network: Q_target(s', a*)
            best_next = next_q_target.gather(1, best_action).squeeze(1)
        else:
            # Standard DQN: the target network both selects and evaluates (max over legal moves)
            next_q = next_q_target.masked_fill(~next_masks, float('-inf'))  # illegal moves can never be the max
            best_next = next_q.max(dim=1).values                     # max_a' Q_target(s', a')
        # After a win/loss there is no future: the target is just the reward. (A cut-off game is
        # not "terminated" - it bootstraps normally, because the position itself still had a future.)
        has_future = ~terminated & next_masks.any(dim=1)
        best_next = torch.where(has_future, best_next, torch.zeros_like(best_next))
        targets = rewards + gamma * best_next                        # (B,)

    # 3. Loss: Huber = squared error for small errors, absolute error for big ones (more stable)
    loss = F.smooth_l1_loss(q_taken, targets)

    # 4. Backpropagation + Adam step (gradient clipped so one bad batch cannot wreck the network)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
    optimizer.step()
    return loss.item(), q_taken.mean().item()


def epsilon_at(cfg, episode: int) -> float:
    """Linear decay from epsilon_start to epsilon_end over the first epsilon_decay_episodes."""
    frac = min(1.0, episode / max(1, cfg['epsilon_decay_episodes']))
    return cfg['epsilon_start'] + frac * (cfg['epsilon_end'] - cfg['epsilon_start'])


# =========================================================================== training loop
def train(cfg=CONFIG, resume: bool = False):
    torch.manual_seed(cfg['seed'])
    device = cfg['device']
    run_name = cfg['run_name'] or 'dqn_' + cfg['model']

    # --- the online network (the one that learns) ----------------------------------------------
    extra = {}
    if resume:
        net, extra = load_checkpoint(run_name, device)
        print('Resumed %s (%s) from episode %i' % (run_name, net.model_name, extra.get('episode', 0)))
    else:
        net = create_model(cfg['model'], board_size=cfg['board_size'], **cfg['model_kwargs']).to(device)
    net.train()
    print('Model %s %s on %ix%i: %i parameters, %i inputs -> %i Q-values -> checkpoints/%s.pt'
          % (net.model_name, net.config, net.board_size, net.board_size, net.num_parameters(),
             net.obs_size, net.n_actions, run_name))
    print('Algorithm: %s' % ('Double DQN' if cfg['double_dqn'] else 'DQN'))

    # --- the target network: a frozen copy, only used to compute targets ----------------------
    target_net = copy.deepcopy(net)
    target_net.eval()
    for p in target_net.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(net.parameters(), lr=cfg['learning_rate'])
    if 'optimizer' in extra:
        optimizer.load_state_dict(extra['optimizer'])

    start_episode = extra.get('episode', 0)
    total_steps = extra.get('total_steps', 0)    # moves played by the agent
    grad_steps = extra.get('grad_steps', 0)      # gradient steps taken
    history = extra.get('history', [])           # one row per evaluation
    # The buffer is not saved (too big): after --resume it fills up again during `warmup` moves.
    buffer = ReplayBuffer(cfg['buffer_size'], net.obs_size, net.n_actions, seed=cfg['seed'])

    # --- environment: the opponent plays inside env.step, so from the agent's side it is a
    #     normal single-agent problem. The agent is red or blue at random each game.
    opponents = {
        'random': lambda: RandomAgent(seed=cfg['seed']),
        'greedy': lambda: GreedyPathAgent(epsilon=cfg['opponent_epsilon'], seed=cfg['seed']),
        'heuristic': lambda: HeuristicAgent(epsilon=cfg['opponent_epsilon'], seed=cfg['seed']),
    }
    env = QuoridorEnv(opponent=opponents[cfg['opponent']](),
                      agent_player='random', max_turns=cfg['max_turns'],
                      include_distances=net.include_distances,
                      distance_reward=cfg['distance_reward'], seed=cfg['seed'] + start_episode,
                      board_size=net.board_size)
    agent = TorchAgent(net, device=device, seed=cfg['seed'] + start_episode)  # acts with the online net

    t0 = time.time()
    returns, losses, q_means = [], [], []
    for episode in range(start_episode + 1, start_episode + cfg['episodes'] + 1):
        agent.epsilon = epsilon_at(cfg, episode)

        # ---------------- play one game; learn after EVERY move ----------------
        obs, info = env.reset()
        done, episode_return = False, 0.0
        while not done:
            # 1. act: epsilon-greedy on the current network, legal moves only
            action = agent.act(obs, info['action_mask'])
            # 2. the environment plays the move AND the opponent's reply -> s' is our next turn
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            # 3. remember the transition (s, a, r, s', legal moves in s', game over?)
            buffer.add(obs, action, reward, next_obs, info['action_mask'], terminated)
            episode_return += reward
            obs = next_obs
            total_steps += 1

            # 4. learn: one gradient step on a random batch of old and new transitions
            if len(buffer) >= cfg['warmup'] and total_steps % cfg['train_every'] == 0:
                batch = buffer.sample(cfg['batch_size'], device)
                loss, q_mean = dqn_update(net, target_net, optimizer, batch, cfg['gamma'], cfg['grad_clip'],
                                          double_dqn=cfg['double_dqn'])
                losses.append(loss)
                q_means.append(q_mean)
                grad_steps += 1
                # 5. every target_update steps: the target network catches up with the online one
                if grad_steps % cfg['target_update'] == 0:
                    target_net.load_state_dict(net.state_dict())
        returns.append(episode_return)

        # ---------------- evaluate (greedy, no exploration) and save ----------------
        if episode % cfg['eval_every'] == 0:
            greedy = TorchAgent(net, device=device)
            eps = cfg['eval_opponent_epsilon']
            wins = {
                'random': evaluate(greedy, opponent='random', n_games=cfg['eval_games'], seed=episode),
                'greedy': evaluate(greedy, opponent=GreedyPathAgent(epsilon=eps, seed=episode),
                                   n_games=cfg['eval_games'], seed=episode),
                'heuristic': evaluate(greedy, opponent=HeuristicAgent(epsilon=eps, seed=episode),
                                      n_games=cfg['eval_games'], seed=episode),
            }
            row = {
                'episode': episode, 'steps': total_steps, 'epsilon': agent.epsilon,
                'loss': float(np.mean(losses)) if losses else float('nan'),
                'q_mean': float(np.mean(q_means)) if q_means else float('nan'),
                'train_return': float(np.mean(returns)),
                **{'win_' + k: v['win_rate'] for k, v in wins.items()},
            }
            history.append(row)
            print('ep %6i | steps %8i | eps %.2f | loss %.4f | Q %+.3f | train return %+.2f | '
                  'win vs random %3.0f%% greedy %3.0f%% heuristic %3.0f%% | buffer %6i | %.0fs'
                  % (episode, total_steps, agent.epsilon, row['loss'], row['q_mean'], row['train_return'],
                     100 * row['win_random'], 100 * row['win_greedy'], 100 * row['win_heuristic'],
                     len(buffer), time.time() - t0))
            returns, losses, q_means = [], [], []
            save_checkpoint(net, run_name, episode=episode, total_steps=total_steps, grad_steps=grad_steps,
                            optimizer=optimizer.state_dict(), history=history,
                            algorithm='double_dqn' if cfg['double_dqn'] else 'dqn',
                            win_rate_heuristic=row['win_heuristic'])


def print_overview():
    print('Models:')
    for name in available_models():
        print('  %-12s %s' % (name, get_model_class(name).description))
    print('Checkpoints:')
    for path in list_checkpoints() or []:
        info = checkpoint_info(path)
        print('  %-20s %-10s %ix%i' % (path.stem, info['model_name'], info['board_size'], info['board_size']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a Quoridor model with DQN')
    parser.add_argument('--model', help='model name (default: CONFIG["model"])')
    parser.add_argument('--run', help='checkpoint / run name (default: dqn_<model>)')
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--resume', action='store_true', help='continue from checkpoints/<run>.pt')
    parser.add_argument('--list', action='store_true', help='list models and checkpoints, then exit')
    parser.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE',
                        help='override any CONFIG value, e.g. --set board_size=5 opponent=greedy learning_rate=2e-4')
    args = parser.parse_args()

    if args.list:
        print_overview()
    else:
        cfg = dict(CONFIG)
        for item in args.set:
            key, sep, text = item.partition('=')
            if not sep or key not in CONFIG:
                parser.error('--set %r: use KEY=VALUE with a CONFIG key: %s' % (item, ', '.join(CONFIG)))
            try:
                value = ast.literal_eval(text)   # numbers, True/False, None, tuples, dicts
            except (ValueError, SyntaxError):
                value = text                     # plain words, e.g. opponent=greedy
            cfg[key] = value
            print('CONFIG %s = %r' % (key, value))
        if args.model:
            cfg['model'] = args.model
        if args.run:
            cfg['run_name'] = args.run
        if args.episodes:
            cfg['episodes'] = args.episodes
        train(cfg, resume=args.resume)
