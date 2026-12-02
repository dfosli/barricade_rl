"""Workspace entry point for the Quoridor game.

Opens the game window. Board size, level, debug mode and cache are chosen in the menu. Each seat
can be Human, Built-in AI, Heuristic bot, or any saved model: every checkpoints/<run>.pt (network)
and checkpoints/<run>.qtable (Q-table) appears as "RL: <run>" (newest first), but only on the
board size it was trained for. Train models with train.py.
"""
from models import checkpoint_info, list_checkpoints, load_agent
from quoridor_rl import HeuristicAgent
from quoridor_rl.engine_bridge import launch_gui


def menu_agents():
    """Player types offered in the menu besides Human / Built-in AI.
    Returns ({label: factory()}, {label: board size}); the Heuristic bot plays every size."""
    agents, sizes = {}, {}
    for path in list_checkpoints():
        label = 'RL: %s' % path.stem
        if label in agents:  # a network and a Q-table with the same name
            label = 'RL: %s%s' % (path.stem, path.suffix)
        try:
            sizes[label] = checkpoint_info(path)['board_size']
        except Exception as e:  # an unreadable file should not break the menu
            print('WARNING: skipping checkpoint %s (%s)' % (path.name, e))
            continue
        agents[label] = lambda p=path: load_agent(p)
    agents['Heuristic bot'] = HeuristicAgent
    return agents, sizes


if __name__ == '__main__':
    raise SystemExit(launch_gui(*menu_agents()))
