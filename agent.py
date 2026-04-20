import math
import random
import sys

from oxono import Game


_existing_agent_module = sys.modules.get('agent')
if _existing_agent_module is not None and hasattr(_existing_agent_module, 'Agent'):
    Agent = _existing_agent_module.Agent
else:
    class Agent:
        def __init__(self, player):
            self.player = player

        def act(self, state, remaining_time):
            raise NotImplementedError


class RandomAgent(Agent):
    def act(self, state, remaining_time):
        actions = list(Game.actions(state))
        return random.choice(actions)


class AlphaBetaAgent(Agent):
    DEPTH = 2

    def __init__(self, player):
        super().__init__(player)

    def act(self, state, remaining_time):
        actions = list(Game.actions(state))
        if not actions:
            return None

        best_score = -math.inf
        best_action = actions[0]
        for action in actions:
            nxt = state.copy()
            Game.apply(nxt, action)
            score = -self._ab(nxt, self.DEPTH - 1, -math.inf, math.inf)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    def _ab(self, state, depth, alpha, beta):
        if Game.is_terminal(state):
            u = Game.utility(state, self.player)
            return 100000 if u > 0 else (-100000 if u < 0 else 0)
        if depth == 0:
            return self._eval(state)

        for action in Game.actions(state):
            nxt = state.copy()
            Game.apply(nxt, action)
            score = -self._ab(nxt, depth - 1, -beta, -alpha)
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return alpha

    def _eval(self, state):
        me = self.player
        score = 0
        board = state.board
        for r in range(6):
            for c in range(6):
                cell = board[r][c]
                if cell:
                    _, owner = cell
                    score += 1 if owner == me else -1
        return score