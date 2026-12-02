"""Tabular Q-learning or SARSA on the 5x5 board (baseline before function approximation).
    NOTE: This file is currently not implemented, as I am not spending time on this currently. possible in the future.

    python rl-program/train_tabular.py                  # trains with CONFIG below
    python rl-program/train_tabular.py --algorithm sarsa --run tabular_sarsa
    python rl-program/train_tabular.py --episodes 50000
    python rl-program/train_tabular.py --resume         # continue from checkpoints/<run>.qtable

Then play it:  python rl-program/main.py  ->  Board size 5 x 5  ->  choose "RL: <run>" as a player.

Update after every move of the agent (s, a -> reward r, next position s'):
    target  = r                                   if the game ended
            = r + gamma * max_a' Q(s', a')        Q-learning: the BEST next action (off-policy)
            = r + gamma * Q(s', a')               SARSA: the next action it ACTUALLY plays, chosen
                                                  epsilon-greedily, exploration included (on-policy)
    Q(s, a) += alpha * (target - Q(s, a))
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from quoridor_rl import GreedyPathAgent, HeuristicAgent, QuoridorEnv, RandomAgent, TabularQAgent, evaluate

CONFIG = {
    'run_name': 'resumes_sarsa_80kEp',
    'board_size': 5,
    'algorithm': 'sarsa',    # 'q_learning' or 'sarsa' (see the docstring above)
    'episodes': 20000,
    'alpha': 0.2,                 # learning rate: how far Q moves toward the target each update
    'gamma': 0.95,                # discount: a win k moves later is worth gamma**k now
    'epsilon': 0.05,               # exploration at the start ...
    'epsilon_min': 0.05,          # ... decayed linearly to this by the last episode
    'initial_q': -0.3,            # value of untried actions. < 0 (pessimistic) works much better here:
                                  # with 0, every loss makes untried random walls look better than
                                  # the moves it knows, so it never settles. > 0 explores even more.
    'mirror': True,               # a position and its left-right mirror image share one table entry:
                                  # everything learned counts for both, and they count as one state
    'opponent': 'heuristic',         # 'random', 'greedy' or 'heuristic'
    'opponent_epsilon': 0.1,      # fraction of random moves of greedy/heuristic (makes it beatable)
    'max_turns': 100,
    'eval_every': 2000,
    'eval_games': 100,
    'eval_opponent_epsilon': 0.1,  # random moves of the greedy/heuristic bots in evaluation. With 0 they
                                   # play the same game every time, and the agent can win by memorizing it.
    'seed': 0,
}


def make_opponent(cfg):
    seed = cfg['seed'] + 1
    if cfg['opponent'] == 'random':
        return RandomAgent(seed=seed)
    if cfg['opponent'] == 'greedy':
        return GreedyPathAgent(epsilon=cfg['opponent_epsilon'], seed=seed)
    if cfg['opponent'] == 'heuristic':
        return HeuristicAgent(epsilon=cfg['opponent_epsilon'], seed=seed)
    raise ValueError('Unknown opponent %r' % cfg['opponent'])


def q_learning_episode(env: QuoridorEnv, agent: TabularQAgent, alpha: float, gamma: float) -> float:
    """Play one game and update the table after every move. Returns the final reward (+1 / -1 / 0)."""
    obs, info = env.reset()
    reward, done = 0.0, False
    while not done:
        action = agent.act(obs, info['action_mask'])
        next_obs, reward, terminated, truncated, info = env.step(action)

        # ---- the Q-learning update ----
        q = agent.row(obs)
        if terminated:
            target = reward
        else:
            target = reward + gamma * agent.best_value(next_obs, info['action_mask'])
        q[action] += alpha * (target - q[action])
        # -------------------------------

        obs, done = next_obs, terminated or truncated
    return reward


def sarsa_episode(env: QuoridorEnv, agent: TabularQAgent, alpha: float, gamma: float) -> float:
    """Play one game with SARSA updates. Returns the final reward (+1 / -1 / 0).

    The next action is chosen BEFORE the update (the target needs it) and is then really played
    in the next step, so the values learned are those of the epsilon-greedy policy itself."""
    obs, info = env.reset()
    action = agent.act(obs, info['action_mask'])
    reward, done = 0.0, False
    while not done:
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Choose the next action now (not if the game is over: there is no next move)
        next_action = None if terminated else agent.act(next_obs, info['action_mask'])

        # ---- the SARSA update ----
        q = agent.row(obs)
        if terminated:
            target = reward
        else:
            target = reward + gamma * agent.values(next_obs)[next_action]
        q[action] += alpha * (target - q[action])
        # --------------------------

        obs, action = next_obs, next_action  # the chosen next action is the one played next
    return reward


EPISODE_FUNCTIONS = {'q_learning': q_learning_episode, 'sarsa': sarsa_episode}


def train(cfg=CONFIG, resume: bool = False):
    if cfg['algorithm'] not in EPISODE_FUNCTIONS:
        raise ValueError('Unknown algorithm %r, use one of %s' % (cfg['algorithm'], list(EPISODE_FUNCTIONS)))
    play_episode = EPISODE_FUNCTIONS[cfg['algorithm']]

    if resume:
        agent = TabularQAgent.load(cfg['run_name'], seed=cfg['seed'])
        start = agent.extra.get('episode', 0)
        print('Resumed %s: %i states, episode %i' % (cfg['run_name'], agent.num_states, start))
        trained_with = agent.extra.get('algorithm', 'q_learning')  # tables saved before SARSA existed
        if trained_with != cfg['algorithm']:
            print('WARNING: this table was trained with %s, now continuing with %s'
                  % (trained_with, cfg['algorithm']))
    else:
        agent = TabularQAgent(board_size=cfg['board_size'], initial_q=cfg['initial_q'], seed=cfg['seed'],
                              mirror=cfg['mirror'])
        start = 0
    print('Algorithm: %s | mirror symmetry: %s' % (cfg['algorithm'], 'on' if agent.mirror else 'off'))

    env = QuoridorEnv(opponent=make_opponent(cfg), agent_player='random', board_size=cfg['board_size'],
                      max_turns=cfg['max_turns'], include_distances=False, seed=cfg['seed'])

    t0, rewards = time.time(), []
    for episode in range(start + 1, start + cfg['episodes'] + 1):
        progress = (episode - start) / cfg['episodes']
        agent.epsilon = cfg['epsilon'] + (cfg['epsilon_min'] - cfg['epsilon']) * progress
        rewards.append(play_episode(env, agent, cfg['alpha'], cfg['gamma']))

        if episode % cfg['eval_every'] == 0:
            eps, agent.epsilon = agent.epsilon, 0.0  # evaluate the greedy policy
            e = cfg['eval_opponent_epsilon']
            eval_opponents = (('random', 'random'),
                              ('greedy', GreedyPathAgent(epsilon=e, seed=episode)),
                              ('heuristic', HeuristicAgent(epsilon=e, seed=episode)))
            results = {name: evaluate(agent, opponent=opp, n_games=cfg['eval_games'], seed=episode)['win_rate']
                       for name, opp in eval_opponents}
            agent.epsilon = eps
            print('ep %6i | states %7i | train win %3.0f%% | vs random %3.0f%% | greedy %3.0f%% | heuristic %3.0f%% | %.0fs'
                  % (episode, agent.num_states, 50 + 50 * np.mean(rewards[-cfg['eval_every']:]),
                     100 * results['random'], 100 * results['greedy'], 100 * results['heuristic'],
                     time.time() - t0))
            agent.save(cfg['run_name'], episode=episode, algorithm=cfg['algorithm'],
                       **{'win_' + k: v for k, v in results.items()})

    path = agent.save(cfg['run_name'], episode=start + cfg['episodes'], algorithm=cfg['algorithm'])
    print('Saved %s (%i states)' % (path, agent.num_states))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Tabular Q-learning / SARSA on the 5x5 board')
    parser.add_argument('--algorithm', choices=sorted(EPISODE_FUNCTIONS),
                        help='q_learning or sarsa (default: CONFIG["algorithm"])')
    parser.add_argument('--run', help='checkpoint name (default: CONFIG["run_name"])')
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = dict(CONFIG)
    if args.run:
        cfg['run_name'] = args.run
    if args.episodes:
        cfg['episodes'] = args.episodes
    if args.algorithm:
        cfg['algorithm'] = args.algorithm
    train(cfg, resume=args.resume)
