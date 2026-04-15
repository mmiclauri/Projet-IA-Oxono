import math
import sys
import time

from oxono import Game


_existing_agent_module = sys.modules.get('agent')
if _existing_agent_module is not None and hasattr(_existing_agent_module, 'Agent'):
    # Reuse the canonical base class if already imported by the runner.
    Agent = _existing_agent_module.Agent
else:
    class Agent:
        """
        Abstract base class that every agent must extend.

        To implement your own agent, create a new class that inherits from Agent
        and overrides the act() method.

        Attributes
        ----------
        player : int
            The index assigned to this agent for the current game (0 or 1).
        """

        def __init__(self, player):
            """
            Initialise the agent.

            This constructor is called once before the game starts. You may override
            it to set up any data structures or models your agent needs, as long as
            you call super().__init__(player) first and your constructor expect only
            the player parameter.

            Parameters
            ----------
            player : int
                The index assigned to this agent for the current game (0 or 1).
            """
            self.player = player

        def act(self, state, remaining_time):
            """
            Choose and return an action for the current turn.

            This method is called once per turn and must return a legal action
            before remaining_time runs out. If it raises an exception, returns an
            illegal action, or exceeds the time limit, the game is lost.

            Parameters
            ----------
            state : State
                The current game state.
            remaining_time : float
                Total seconds remaining on your clock for the rest of the game.

            Returns
            -------
            tuple
                A legal action. Must be present in Game.actions(state).
            """
            raise NotImplementedError


class BestAgent(Agent):
    """
    Competitive Oxono agent using iterative-deepening alpha-beta search.

    Design goals:
    - Single-file and dependency-free for easy submission.
    - Time-safe: always returns a legal action under pressure.
    - Strong tactical play: immediate win/loss detection plus pruning.
    """

    WIN_SCORE = 10**9

    def __init__(self, player):
        super().__init__(player)
        self._deadline = 0.0
        self._tt = {}
        self._last_best = None

    def act(self, state, remaining_time):
        actions = list(Game.actions(state))
        if not actions:
            # Defensive fallback; manager should normally never call this with no legal action.
            return ('O', state.totem_O, state.totem_O)

        # Forced tactical win in 1 ply.
        winning = self._find_immediate_winning_action(state, actions)
        if winning is not None:
            self._last_best = winning
            return winning

        # Keep a conservative per-move budget from the remaining global clock.
        # We reserve plenty of time for future turns and avoid hard timeouts.
        move_budget = self._compute_budget(remaining_time)
        self._deadline = time.perf_counter() + move_budget

        best_action = self._last_best if self._last_best in actions else actions[0]
        ordered_root = self._order_actions(state, actions, self._last_best)

        depth = 1
        while True:
            try:
                score, action = self._negamax_root(state, ordered_root, depth)
                if action is not None:
                    best_action = action
                    self._last_best = action
                    ordered_root = self._order_actions(state, actions, action)
                depth += 1
                if score >= self.WIN_SCORE // 2:
                    break
            except TimeoutError:
                break

        return best_action

    def _compute_budget(self, remaining_time):
        if remaining_time <= 0.2:
            return 0.02
        if remaining_time <= 1.0:
            return 0.04
        return min(1.2, max(0.06, remaining_time * 0.07))

    def _check_time(self):
        if time.perf_counter() >= self._deadline:
            raise TimeoutError

    def _state_key(self, state):
        flat = []
        for row in state.board:
            for cell in row:
                if cell is None:
                    flat.append(0)
                else:
                    symbol, owner = cell
                    if symbol == 'x':
                        flat.append(1 if owner == 0 else 2)
                    else:
                        flat.append(3 if owner == 0 else 4)
        return (
            tuple(flat),
            state.totem_O,
            state.totem_X,
            state.current_player,
            state.pieces_x[0],
            state.pieces_x[1],
            state.pieces_o[0],
            state.pieces_o[1],
            state.last_move,
        )

    def _find_immediate_winning_action(self, state, actions):
        for action in actions:
            nxt = state.copy()
            Game.apply(nxt, action)
            if Game.is_terminal(nxt) and Game.utility(nxt, self.player) > 0:
                return action
        return None

    def _action_order_score(self, action, preferred_action):
        score = 0
        if preferred_action is not None and action == preferred_action:
            score += 100000

        (_, totem_pos, piece_pos) = action
        tr, tc = totem_pos
        pr, pc = piece_pos

        # Center-favoring tie-breakers for more connected play.
        score -= abs(2.5 - tr) + abs(2.5 - tc)
        score -= 1.25 * (abs(2.5 - pr) + abs(2.5 - pc))

        # Prefer actions where piece is next to moved totem (usually more tactical).
        score += 4 - (abs(tr - pr) + abs(tc - pc))
        return score

    def _order_actions(self, state, actions, preferred_action):
        # Quick tactical pre-check: put immediate winning actions first.
        tactical = []
        quiet = []
        for action in actions:
            nxt = state.copy()
            Game.apply(nxt, action)
            if Game.is_terminal(nxt) and Game.utility(nxt, self.player) > 0:
                tactical.append((10**7, action))
            else:
                quiet.append((self._action_order_score(action, preferred_action), action))

        tactical.sort(key=lambda x: x[0], reverse=True)
        quiet.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in tactical] + [a for _, a in quiet]

    def _negamax_root(self, state, actions, depth):
        self._check_time()
        alpha = -math.inf
        beta = math.inf
        best_score = -math.inf
        best_action = actions[0] if actions else None

        for action in actions:
            self._check_time()
            nxt = state.copy()
            Game.apply(nxt, action)
            score = -self._negamax(nxt, depth - 1, -beta, -alpha)
            if score > best_score:
                best_score = score
                best_action = action
            if score > alpha:
                alpha = score

        return best_score, best_action

    def _negamax(self, state, depth, alpha, beta):
        self._check_time()

        if Game.is_terminal(state):
            u = Game.utility(state, self.player)
            if u > 0:
                return self.WIN_SCORE
            if u < 0:
                return -self.WIN_SCORE
            return 0

        if depth <= 0:
            return self._evaluate(state)

        key = (self._state_key(state), depth)
        tt_entry = self._tt.get(key)
        if tt_entry is not None:
            return tt_entry

        actions = list(Game.actions(state))
        if not actions:
            # Should rarely happen in this game, but keep search total.
            return self._evaluate(state)

        # Reuse previously stored principal move for better pruning.
        preferred = self._last_best if state.current_player == self.player else None
        ordered = self._order_actions(state, actions, preferred)

        best = -math.inf
        for action in ordered:
            self._check_time()
            nxt = state.copy()
            Game.apply(nxt, action)
            score = -self._negamax(nxt, depth - 1, -beta, -alpha)
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break

        self._tt[key] = best
        return best

    def _evaluate(self, state):
        # Mobility component.
        my_turn = state.current_player == self.player
        my_actions = len(Game.actions(state))

        opp_state = state.copy()
        opp_state.current_player = 1 - opp_state.current_player
        opp_actions = len(Game.actions(opp_state))

        score = 2.2 * (my_actions - opp_actions)
        if not my_turn:
            score = -score

        # Piece reserves: flexibility to keep both totems available later.
        me = self.player
        op = 1 - self.player
        my_reserve = state.pieces_x[me] + state.pieces_o[me]
        op_reserve = state.pieces_x[op] + state.pieces_o[op]
        score += 6.0 * (my_reserve - op_reserve)

        # Line potential over all horizontal/vertical windows of length 4.
        board = state.board

        for r in range(6):
            for c in range(3):
                seg = [board[r][c + i] for i in range(4)]
                score += self._segment_score(seg)
        for c in range(6):
            for r in range(3):
                seg = [board[r + i][c] for i in range(4)]
                score += self._segment_score(seg)

        return score

    def _segment_score(self, segment):
        # Evaluate both win conditions: same owner color, and same symbol.
        colors = [None if cell is None else cell[1] for cell in segment]
        symbols = [None if cell is None else cell[0] for cell in segment]

        score = 0.0

        # Color-line potential (player ownership).
        my = self.player
        op = 1 - self.player
        my_count = sum(1 for c in colors if c == my)
        op_count = sum(1 for c in colors if c == op)
        empty = 4 - my_count - op_count
        score += self._pattern_score(my_count, op_count, empty)

        # Symbol-line potential (x and o regardless of owner).
        x_count = sum(1 for s in symbols if s == 'x')
        o_count = sum(1 for s in symbols if s == 'o')
        empty_sym = 4 - x_count - o_count
        if x_count > 0 and o_count == 0:
            score += [0, 2, 18, 1800, 0][x_count]
            if empty_sym == 1:
                score += 120
        elif o_count > 0 and x_count == 0:
            score += [0, 2, 18, 1800, 0][o_count]
            if empty_sym == 1:
                score += 120

        return score

    def _pattern_score(self, my_count, op_count, empty):
        if my_count > 0 and op_count > 0:
            return 0.0
        if my_count == 4:
            return 200000.0
        if op_count == 4:
            return -220000.0
        if my_count == 3 and empty == 1:
            return 5000.0
        if op_count == 3 and empty == 1:
            return -7000.0
        if my_count == 2 and empty == 2:
            return 220.0
        if op_count == 2 and empty == 2:
            return -260.0
        if my_count == 1 and empty == 3:
            return 14.0
        if op_count == 1 and empty == 3:
            return -16.0
        return 0.0