import time
from math import inf
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

import helpers
from agents.agent import Agent
from constants import LARGE, OBSTACLE, WIN_LENGTH
from helpers import Move
from store import register_agent


@register_agent("student_agent")  # do not change this string
class StudentAgent(Agent):
    """
    Baseline agent: minimax + ab pruning + basic eval function with intuitive heuristics
    """

    def __init__(self) -> None:
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

        # config consts
        self.MINIMAX_DEPTH = 2

    def step(
        self,
        board: NDArray[np.int8],
        reserves: NDArray[np.int8],
        player: int,
        opponent: int,
    ) -> Move | None:
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        _start = time.perf_counter()

        # run minimax
        best_move, _ = self.minimax(board, reserves, player, opponent, True, 0, -inf, inf)

        return best_move

    def minimax(
        self,
        board: NDArray[np.int8],
        reserves: NDArray[np.int8],
        player: int,
        opponent: int,
        max_turn: bool,
        depth: int,
        alpha: float,
        beta: float,
    ) -> Tuple[Optional[Move], float]:
        curr = player if max_turn else opponent

        # reached max depth
        if depth == self.MINIMAX_DEPTH:
            return None, self.eval(board, player, opponent)

        # get legal moves
        moves = helpers.get_valid_moves(board, reserves, curr, True)
        if not moves:
            score = -inf if max_turn else inf
            return None, score

        best_score, best_move = -inf if max_turn else inf, None
        for move in moves:
            # apply move to get new state
            new_board, new_reserves = helpers.copy_state(board, reserves)
            helpers.execute_move(new_board, new_reserves, curr, move, True)

            # check for win condition
            winner = helpers.check_winner(new_board, curr)

            # compute score
            if winner == player:
                score = 1_000_000 - depth
            elif winner == opponent:
                score = -1_000_000 + depth
            else:
                # recursively run minimax on next layer
                _, score = self.minimax(
                    new_board, new_reserves, player, opponent, not max_turn, depth + 1, alpha, beta
                )

            # compare to best seen so far
            if (
                not best_move
                or (max_turn and score > best_score)
                or (not max_turn and score < best_score)
            ):
                best_score, best_move = score, move

            # ab pruning
            if max_turn:
                alpha = max(best_score, alpha)
            else:
                beta = min(best_score, beta)

            if alpha >= beta:
                break

        return best_move, best_score

    def eval(self, board: NDArray[np.int8], player: int, opponent: int) -> float:
        owners, sizes = helpers.top_view(board)
        score = 0
        weights = [0, 1, 10, 100, inf]

        for line in helpers.LINES[WIN_LENGTH]:
            # skip lines containing obstacle since impossible to win
            if any(owners[r, c] == OBSTACLE for r, c in line):
                continue

            me = 0
            opp = 0
            for r, c in line:
                owner = owners[r, c]
                me += owner == player
                opp += owner == opponent

            my_large_cnt = any(owners[r, c] == player and sizes[r, c] == LARGE for r, c in line)
            opp_large_cnt = any(owners[r, c] == opponent and sizes[r, c] == LARGE for r, c in line)

            # i don't have good control over this line
            if not my_large_cnt:
                score -= weights[opp]

            # enemy doesn't have good control over this line
            if not opp_large_cnt:
                score += weights[me]

        return score
