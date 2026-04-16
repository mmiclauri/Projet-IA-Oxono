"""Baseline MCTS agent — UCT standard, rollouts aléatoires."""
import math
import time
import random
from agent import Agent
from oxono import Game


class Node:
    __slots__ = ['state', 'parent', 'action', 'children', 'wins', 'visits', 'untried']

    def __init__(self, state, parent=None, action=None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children = []
        self.wins = 0.0
        self.visits = 0
        self.untried = list(Game.actions(state))

    def uct_select(self, c=1.414):
        log_parent = math.log(self.visits)
        return max(self.children,
                   key=lambda ch: ch.wins / ch.visits + c * math.sqrt(log_parent / ch.visits))

    def expand(self):
        action = self.untried.pop(random.randrange(len(self.untried)))
        nxt = self.state.copy()
        Game.apply(nxt, action)
        child = Node(nxt, parent=self, action=action)
        self.children.append(child)
        return child

    def is_fully_expanded(self):
        return len(self.untried) == 0

    def is_terminal(self):
        return Game.is_terminal(self.state)


class BaselineMCTS(Agent):

    def __init__(self, player):
        super().__init__(player)

    def act(self, state, remaining_time):
        budget = min(1.0, remaining_time * 0.05)
        deadline = time.perf_counter() + budget

        root = Node(state)
        while time.perf_counter() < deadline:
            node = self._select(root)
            if not node.is_terminal():
                node = node.expand()
            result = self._rollout(node.state)
            self._backprop(node, result)

        if not root.children:
            return list(Game.actions(state))[0]
        best = max(root.children, key=lambda c: c.visits)
        return best.action

    def _select(self, node):
        while not node.is_terminal():
            if not node.is_fully_expanded():
                return node
            node = node.uct_select()
        return node

    def _rollout(self, state):
        st = state.copy()
        depth = 0
        while not Game.is_terminal(st) and depth < 40:
            acts = list(Game.actions(st))
            if not acts:
                break
            Game.apply(st, random.choice(acts))
            depth += 1
        return Game.utility(st, self.player)

    def _backprop(self, node, result):
        while node is not None:
            node.visits += 1
            node.wins += result
            node = node.parent
