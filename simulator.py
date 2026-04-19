import argparse
import time
from pathlib import Path

from manager import AgentProcess, Manager, find_agent_class
from oxono import Game, State


class AgentSimulator:
    """Run local simulations without modifying the submission agent file."""

    def __init__(self, agent_p0: str, agent_p1: str, time_limit: int = 300):
        self.agent_files = [agent_p0, agent_p1]
        self.time_limit = time_limit

        for agent_file in self.agent_files:
            if find_agent_class(agent_file) is None:
                raise ValueError(f"No Agent subclass found in {agent_file}.")

    def run_realtime(self, delay_seconds: float = 1.0, show_actions: bool = True):
        """
        Run one game and print each turn/action in real-time.

        Returns
        -------
        dict
            Summary including winner, result tuple, turns and reason.
        """
        state = State()
        remaining = [float(self.time_limit), float(self.time_limit)]
        turn_count = 0
        reason = "terminal"

        a0 = AgentProcess(self.agent_files[0], 0)
        a1 = AgentProcess(self.agent_files[1], 1)

        try:
            while not Game.is_terminal(state) and all(t > 0 for t in remaining):
                current = Game.to_move(state)
                agent = a0 if current == 0 else a1

                try:
                    action, elapsed = agent.get_action(state.copy(), remaining[current])
                except TimeoutError:
                    winner = 1 - current
                    reason = "timeout"
                    return {
                        "winner": winner,
                        "result": (-1, 1) if current == 0 else (1, -1),
                        "turns": turn_count,
                        "reason": reason,
                    }
                except RuntimeError:
                    winner = 1 - current
                    reason = "exception"
                    return {
                        "winner": winner,
                        "result": (-1, 1) if current == 0 else (1, -1),
                        "turns": turn_count,
                        "reason": reason,
                    }

                remaining[current] -= elapsed
                if action not in Game.actions(state):
                    winner = 1 - current
                    reason = "invalid"
                    return {
                        "winner": winner,
                        "result": (-1, 1) if current == 0 else (1, -1),
                        "turns": turn_count,
                        "reason": reason,
                    }

                Game.apply(state, action)
                turn_count += 1

                if show_actions:
                    print(
                        f"Turn {turn_count:02d} | P{current} -> {action} | "
                        f"t0={remaining[0]:.2f}s t1={remaining[1]:.2f}s"
                    )

                if delay_seconds > 0:
                    time.sleep(delay_seconds)

            if remaining[0] <= 0:
                return {"winner": 1, "result": (-1, 1), "turns": turn_count, "reason": "timeout"}
            if remaining[1] <= 0:
                return {"winner": 0, "result": (1, -1), "turns": turn_count, "reason": "timeout"}

            u0, u1 = Game.utility(state, 0), Game.utility(state, 1)
            winner = None
            if u0 > u1:
                winner = 0
            elif u1 > u0:
                winner = 1
            return {"winner": winner, "result": (u0, u1), "turns": turn_count, "reason": reason}

        finally:
            a0.shutdown()
            a1.shutdown()

    def run_summary(self, log_path: str | None = None):
        """
        Run one game quickly and return summary details.

        If log_path is provided, the manager log is saved and can be used to
        inspect exact actions turn-by-turn.
        """
        manager = Manager(agent_files=self.agent_files, time_limit=self.time_limit)
        result = manager.play(path_to_file=log_path)

        turns = None
        if log_path is not None:
            path = Path(log_path)
            if path.exists():
                with path.open("r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f.readlines() if line.strip()]
                turns = max(0, len(lines) - 1)

        winner = None
        if result == (1, -1):
            winner = 0
        elif result == (-1, 1):
            winner = 1

        return {"winner": winner, "result": result, "turns": turns}

    def run_matchup(self, games: int = 20, swap_sides: bool = True):
        """
        Run multiple games and aggregate win/draw statistics.

        Parameters
        ----------
        games : int
            Number of games to run.
        swap_sides : bool
            Alternate which file plays P0/P1 to reduce first-player bias.
        """
        stats = {
            "games": games,
            "wins_agent0": 0,
            "wins_agent1": 0,
            "draws": 0,
            "as_p0": 0,
            "as_p1": 0,
        }

        for i in range(games):
            if swap_sides and (i % 2 == 1):
                p0, p1 = self.agent_files[1], self.agent_files[0]
                agent0_is_p0 = False
            else:
                p0, p1 = self.agent_files[0], self.agent_files[1]
                agent0_is_p0 = True

            manager = Manager(agent_files=[p0, p1], time_limit=self.time_limit)
            result = manager.play(path_to_file=None)

            winner = None
            if result == (1, -1):
                winner = 0
            elif result == (-1, 1):
                winner = 1

            if winner is None:
                stats["draws"] += 1
            elif (winner == 0 and agent0_is_p0) or (winner == 1 and not agent0_is_p0):
                stats["wins_agent0"] += 1
            else:
                stats["wins_agent1"] += 1

            if agent0_is_p0:
                stats["as_p0"] += 1
            else:
                stats["as_p1"] += 1

        return stats


def _print_summary(agent_p0: str, agent_p1: str, summary: dict):
    winner = summary["winner"]
    turns = summary.get("turns")
    result = summary["result"]

    print("\n=== Simulation Result ===")
    print(f"P0: {agent_p0}")
    print(f"P1: {agent_p1}")
    print(f"Utility: {result}")
    if winner is None:
        print("Winner: Draw")
    else:
        print(f"Winner: P{winner} ({agent_p0 if winner == 0 else agent_p1})")
    if turns is not None:
        print(f"Turns: {turns}")


def _print_matchup(agent_0: str, agent_1: str, stats: dict):
    games = stats["games"]
    w0 = stats["wins_agent0"]
    w1 = stats["wins_agent1"]
    d = stats["draws"]

    print("\n=== Matchup Result ===")
    print(f"Agent A: {agent_0}")
    print(f"Agent B: {agent_1}")
    print(f"Games: {games}")
    print(f"Wins A: {w0} ({100.0 * w0 / games:.1f}%)")
    print(f"Wins B: {w1} ({100.0 * w1 / games:.1f}%)")
    print(f"Draws : {d} ({100.0 * d / games:.1f}%)")
    print(f"A played as P0: {stats['as_p0']} | as P1: {stats['as_p1']}")


def main():
    parser = argparse.ArgumentParser(description="Run Oxono simulations with realtime, summary, or matchup mode")
    parser.add_argument("--mode", choices=["realtime", "summary", "matchup"], default="summary")
    parser.add_argument("--p0", type=str, default="agent.py", help="Player 0 file")
    parser.add_argument("--p1", type=str, default="random_agent.py", help="Player 1 file")
    parser.add_argument("--time", type=int, default=300, help="Time limit per player")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between moves in realtime mode")
    parser.add_argument("--quiet", action="store_true", help="Hide per-turn actions in realtime mode")
    parser.add_argument("--log", type=str, default=None, help="Optional path to save manager-compatible game log")
    parser.add_argument("--games", type=int, default=20, help="Number of games in matchup mode")
    parser.add_argument("--no-swap", action="store_true", help="Disable side swapping in matchup mode")
    args = parser.parse_args()

    simulator = AgentSimulator(args.p0, args.p1, time_limit=args.time)

    if args.mode == "realtime":
        summary = simulator.run_realtime(delay_seconds=args.delay, show_actions=not args.quiet)
        _print_summary(args.p0, args.p1, summary)
    elif args.mode == "summary":
        summary = simulator.run_summary(log_path=args.log)
        _print_summary(args.p0, args.p1, summary)
    else:
        stats = simulator.run_matchup(games=max(1, args.games), swap_sides=not args.no_swap)
        _print_matchup(args.p0, args.p1, stats)


if __name__ == "__main__":
    main()
