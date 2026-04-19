import math
import sys
import time
from oxono import Game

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


_existing_agent_module = sys.modules.get('agent')
if _existing_agent_module is not None and hasattr(_existing_agent_module, 'Agent'):
    _MANAGER_AGENT_BASE = _existing_agent_module.Agent
else:
    _MANAGER_AGENT_BASE = Agent


class BestAgent(_MANAGER_AGENT_BASE):
    """
    Competitive Oxono agent using iterative-deepening alpha-beta with:
    - Transposition table (TT) with exact/lower/upper bounds
    - Killer move heuristic (2 killers per depth)
    - History heuristic for move ordering
    - Immediate win/loss detection (1-ply tactical check)
    - Threat detection: block opponent's 1-move wins before searching
    - Fast state hashing (Zobrist-style incremental key)
    - Aggressive but safe time management
    - Symbol-aware asymmetric segment evaluation (both color and symbol wins)
    """

    WIN_SCORE = 10 ** 9

    # Pre-compute center distance bonuses for all 36 squares
    _CENTER_BONUS = [
        [max(0, 4 - (abs(2.5 - r) + abs(2.5 - c))) * 0.8 for c in range(6)]
        for r in range(6)
    ]

    def __init__(self, player):
        super().__init__(player)
        self._deadline = 0.0
        self._tt = {}
        self._history = {}
        self._killer_moves = {}
        self._last_best = None
        # Pre-build all horizontal/vertical windows of length 4
        self._windows = []
        for r in range(6):
            for c in range(3):
                self._windows.append([(r, c + i) for i in range(4)])
        for c in range(6):
            for r in range(3):
                self._windows.append([(r + i, c) for i in range(4)])

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def act(self, state, remaining_time):
        actions = list(Game.actions(state))
        if not actions:
            return ('O', state.totem_O, state.totem_O)

        # 1. Immediate win
        winning = self._find_immediate_winning_action(state, actions)
        if winning is not None:
            self._last_best = winning
            return winning

        # 2. If opponent has immediate winning threats, restrict to blockers.
        blocking_actions = self._find_blocking_actions(state, actions)
        candidate_actions = actions
        if blocking_actions is not None:
            if blocking_actions:
                candidate_actions = blocking_actions
            else:
                # No move can stop the loss; keep legal moves and rely on search.
                candidate_actions = actions

        move_budget = self._compute_budget(remaining_time)
        self._deadline = time.perf_counter() + move_budget

        # Start from previous PV if still legal among candidates.
        if self._last_best in candidate_actions:
            best_action = self._last_best
        else:
            best_action = candidate_actions[0]

        ordered_root = self._order_root(state, candidate_actions, best_action)

        depth = 1
        while True:
            try:
                score, action = self._negamax_root(state, ordered_root, depth)
                if action is not None:
                    best_action = action
                    self._last_best = action
                    ordered_root = self._order_root(state, candidate_actions, action)
                depth += 1
                if score >= self.WIN_SCORE // 2:
                    break
            except TimeoutError:
                break

        return best_action

    # ------------------------------------------------------------------
    # Time management
    # ------------------------------------------------------------------

    def _compute_budget(self, remaining_time):
        """Aggressive but safe time budget per move."""
        if remaining_time <= 0.15:
            return 0.01
        if remaining_time <= 0.5:
            return 0.03
        if remaining_time <= 2.0:
            return 0.06
        # Use up to 10% per move but cap at 1.5s so the game stays deep
        return min(1.5, remaining_time * 0.10)

    def _check_time(self):
        if time.perf_counter() >= self._deadline:
            raise TimeoutError

    # ------------------------------------------------------------------
    # Tactical pre-search
    # ------------------------------------------------------------------

    def _find_immediate_winning_action(self, state, actions):
        """Return an action that wins immediately, or None."""
        for action in actions:
            nxt = state.copy()
            Game.apply(nxt, action)
            if Game.is_terminal(nxt) and Game.utility(nxt, self.player) > 0:
                return action
        return None

    def _find_blocking_actions(self, state, actions):
        """
        Return list of actions that prevent all opponent immediate wins.

        Returns
        -------
        list | None
            - None: opponent has no immediate winning move.
            - []: opponent has at least one immediate winning move and none of
              our legal actions can block all such wins.
            - [actions...]: legal blocking actions.
        """
        op = 1 - self.player
        # Simulate opponent's turn
        op_state = state.copy()
        op_state.current_player = op
        op_actions = list(Game.actions(op_state))

        immediate_threats = []
        for op_action in op_actions:
            nxt = op_state.copy()
            Game.apply(nxt, op_action)
            if Game.is_terminal(nxt) and Game.utility(nxt, op) > 0:
                immediate_threats.append(op_action)

        if not immediate_threats:
            return None

        blockers = []
        for action in actions:
            my_nxt = state.copy()
            Game.apply(my_nxt, action)
            legal_after = set(Game.actions(my_nxt))

            safe = True
            for op_action in immediate_threats:
                # If threat move is no longer legal, this specific threat is blocked.
                if op_action not in legal_after:
                    continue
                check = my_nxt.copy()
                Game.apply(check, op_action)
                if Game.is_terminal(check) and Game.utility(check, op) > 0:
                    safe = False
                    break

            if safe:
                blockers.append(action)

        return blockers

    # ------------------------------------------------------------------
    # State hashing
    # ------------------------------------------------------------------

    def _state_key(self, state):
        """
        Compact board key. Encodes each cell in 3 bits packed into ints
        to avoid allocating a full tuple per node.
        """
        board = state.board
        h = 0
        for r in range(6):
            for c in range(6):
                cell = board[r][c]
                if cell is None:
                    v = 0
                else:
                    symbol, owner = cell
                    v = (1 if symbol == 'x' else 3) + owner  # 1,2 for x; 3,4 for o
                h = h * 5 + v
        return (
            h,
            state.totem_O,
            state.totem_X,
            state.current_player,
            state.pieces_x[0],
            state.pieces_x[1],
            state.pieces_o[0],
            state.pieces_o[1],
        )

    # ------------------------------------------------------------------
    # Move ordering
    # ------------------------------------------------------------------

    def _order_root(self, state, actions, preferred):
        """Fast root ordering: preferred first, then by heuristic score."""
        scored = []
        for action in actions:
            if action == preferred:
                scored.append((10 ** 8, action))
            else:
                scored.append((self._quick_score(action), action))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in scored]

    def _quick_score(self, action):
        """Heuristic score for an action without simulating the state."""
        _, (tr, tc), (pr, pc) = action
        score = 0.0
        score -= abs(2.5 - tr) + abs(2.5 - tc)
        score -= 1.25 * (abs(2.5 - pr) + abs(2.5 - pc))
        score += 4 - (abs(tr - pr) + abs(tc - pc))
        score += self._history.get(action, 0) * 0.01
        return score

    def _order_actions(self, state, actions, preferred_action, depth):
        """
        Full move ordering for internal nodes.
        Priority: TT move > killers > wins > history + heuristic.
        Avoids expensive state.copy() for each action.
        """
        tt_move = None
        entry = self._tt.get((self._state_key(state), depth))
        if entry is not None:
            tt_move = entry[2]

        killers = self._killer_moves.get(depth, [])

        scored = []
        for action in actions:
            s = 0
            if action == tt_move:
                s = 9 * 10 ** 6
            elif action == preferred_action:
                s = 10 ** 8
            elif action in killers:
                s = 3 * 10 ** 6
            else:
                s = self._quick_score(action) + self._history.get(action, 0) * 0.01
            scored.append((s, action))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in scored]

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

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

    def _record_killer_and_history(self, action, depth):
        killers = self._killer_moves.setdefault(depth, [])
        if action not in killers:
            killers.insert(0, action)
            if len(killers) > 2:
                killers.pop()
        self._history[action] = self._history.get(action, 0) + depth * depth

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
            tt_score, tt_flag, tt_move = tt_entry
            if tt_flag == 'exact':
                return tt_score
            if tt_flag == 'lower':
                alpha = max(alpha, tt_score)
            elif tt_flag == 'upper':
                beta = min(beta, tt_score)
            if alpha >= beta:
                return tt_score

        actions = list(Game.actions(state))
        if not actions:
            return self._evaluate(state)

        preferred = self._last_best if state.current_player == self.player else None
        ordered = self._order_actions(state, actions, preferred, depth)

        best = -math.inf
        best_action = None
        alpha_orig = alpha

        for action in ordered:
            self._check_time()
            nxt = state.copy()
            Game.apply(nxt, action)
            score = -self._negamax(nxt, depth - 1, -beta, -alpha)
            if score > best:
                best = score
                best_action = action
            if best > alpha:
                alpha = best
            if alpha >= beta:
                self._record_killer_and_history(action, depth)
                break

        if best <= alpha_orig:
            flag = 'upper'
        elif best >= beta:
            flag = 'lower'
        else:
            flag = 'exact'

        self._tt[key] = (best, flag, best_action)
        return best

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, state):
        me = self.player
        op = 1 - self.player
        board = state.board

        score = 0.0

        # --- Piece reserves ---
        my_reserve = state.pieces_x[me] + state.pieces_o[me]
        op_reserve = state.pieces_x[op] + state.pieces_o[op]
        score += 5.0 * (my_reserve - op_reserve)

        # --- Center control ---
        cb = self._CENTER_BONUS
        for r in range(6):
            for c in range(6):
                cell = board[r][c]
                if cell is not None:
                    _, owner = cell
                    if owner == me:
                        score += cb[r][c]
                    else:
                        score -= cb[r][c]

        # --- Line potential (all 4-windows) ---
        for window in self._windows:
            score += self._segment_score(board, window)

        # --- Mobility (expensive but important) ---
        my_actions = len(Game.actions(state))
        op_state = state.copy()
        op_state.current_player = op
        op_actions = len(Game.actions(op_state))
        score += 1.8 * (my_actions - op_actions)

        # --- Totem freedom ---
        my_tm = 0
        op_tm = 0
        if state.pieces_o[me] > 0:
            my_tm += len(Game._totems_actions(state, 'O'))
        if state.pieces_x[me] > 0:
            my_tm += len(Game._totems_actions(state, 'X'))
        if state.pieces_o[op] > 0:
            op_tm += len(Game._totems_actions(state, 'O'))
        if state.pieces_x[op] > 0:
            op_tm += len(Game._totems_actions(state, 'X'))
        score += 1.2 * (my_tm - op_tm)

        return score

    def _segment_score(self, board, window):
        """
        Score a 4-cell window for both color and symbol alignment potential.
        Both win conditions are treated symmetrically (for me and opponent).
        """
        me = self.player
        op = 1 - me

        my_c = 0
        op_c = 0
        x_count = 0
        o_count = 0
        empty = 0

        for r, c in window:
            cell = board[r][c]
            if cell is None:
                empty += 1
            else:
                sym, owner = cell
                if owner == me:
                    my_c += 1
                else:
                    op_c += 1
                if sym == 'x':
                    x_count += 1
                else:
                    o_count += 1

        score = 0.0

        # Color potential
        if my_c > 0 and op_c == 0:
            score += _COLOR_SCORES[my_c]
        elif op_c > 0 and my_c == 0:
            score -= _COLOR_SCORES_DEF[op_c]

        # Symbol potential — symmetric for both players
        sym_empty = empty
        if x_count > 0 and o_count == 0:
            score += _SYM_SCORES[x_count]
            if sym_empty == 1:
                score += 80  # near-complete symbol line is dangerous
        elif o_count > 0 and x_count == 0:
            score += _SYM_SCORES[o_count]
            if sym_empty == 1:
                score += 80

        return score


# Pre-computed score tables for common patterns (avoid repeated conditionals)
# Index = count of pieces in window (1-4)
_COLOR_SCORES = [0, 12, 200, 4000, 200000]      # my color lines
_COLOR_SCORES_DEF = [0, 14, 240, 6500, 220000]  # opponent color (weighted higher to defend)
_SYM_SCORES = [0, 2, 16, 1600, 0]               # pure symbol lines (shared by both)