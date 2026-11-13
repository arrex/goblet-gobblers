import logging
import time
from math import inf
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

import helpers
from agents.agent import Agent
from constants import BOARD_SIZE, LARGE, MEDIUM, OBSTACLE, SMALL, WIN_LENGTH
from helpers import Move
from store import register_agent

logger = logging.getLogger(__name__)


@register_agent("student_agent")  # do not change this string
class StudentAgent(Agent):
    def __init__(
        self,
        threes_weight=400,  # 3-piece lines in top view
        twos_weight=100,  # 2-piece lines in top view
        ones_weight=10,  # 1-piece lines in top view
        control_weight=10,  # board control rating in top view
        larges_weight=6,  # num of large goblets in reserve
        mediums_weight=3,  # num of medium goblets in reserve
        smalls_weight=1,  # num of small goblets in reserve
    ) -> None:
        """
        Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds.
        """

        super().__init__()
        self.name = "StudentAgent"  # do not modify name

        self.eval_cnt = 0
        self.deadline = 0
        self.cutoff = 1.99

        self.board_scanned = False
        # cache lines blocked by obstacle for faster lookups
        self.obstacle_lines = set()
        self.cell_weights = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)

        self.eval_weights = np.array(
            [
                threes_weight,
                twos_weight,
                ones_weight,
                control_weight,
                larges_weight,
                mediums_weight,
                smalls_weight,
            ],
            dtype=float,
        )

    def scan_board(self, owners: NDArray[np.int8]):
        """
        Count num of winning lines going through each cell to compute cell weights.
        Also cache which lines contain the obstacle for faster lookups.
        """

        for i, line in enumerate(helpers.LINES[WIN_LENGTH]):
            if any(owners[r, c] == OBSTACLE for r, c in line):
                self.obstacle_lines.add(line)

            for r, c in line:
                self.cell_weights[r, c] += 1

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

        self.deadline = time.perf_counter() + self.cutoff
        self.eval_cnt = 0

        # use ids to search for best move
        depth_limit, best_move = 1, None
        while time.perf_counter() < self.deadline:
            try:
                candidate, _ = self.minimax(
                    board, reserves, player, opponent, True, 0, depth_limit, -inf, inf
                )
            except TimeoutError:
                break

            best_move = candidate
            depth_limit += 1

        logger.debug("Evals: %d", self.eval_cnt)
        return best_move

    def minimax(
        self,
        board: NDArray[np.int8],
        reserves: NDArray[np.int8],
        player: int,
        opponent: int,
        max_turn: bool,
        curr_depth: int,
        max_depth: int,
        alpha: float,
        beta: float,
    ) -> Tuple[Optional[Move], float]:
        if time.perf_counter() >= self.deadline:
            raise TimeoutError

        # select curr player
        curr = player if max_turn else opponent

        # reached max depth
        if curr_depth == max_depth:
            return None, self.eval(board, reserves, player, opponent)

        # get legal moves: there will always be at least 1 legal move
        moves = helpers.get_valid_moves(board, reserves, curr, True)

        best_score, best_move = -inf if max_turn else inf, None
        for move in moves:
            if time.perf_counter() >= self.deadline:
                raise TimeoutError

            # apply move to get new state
            new_board, new_reserves = helpers.copy_state(board, reserves)
            helpers.execute_move(new_board, new_reserves, curr, move, True)

            # check for win condition
            winner = helpers.check_winner(new_board, curr)

            # compute score
            if winner == player:
                # subtract depth bc winning earlier is better than later
                score = 1_000_000 - curr_depth
            elif winner == opponent:
                # subtract depth bc losing later is better than earlier
                score = -1_000_000 + curr_depth
            else:
                # recursively run minimax on next layer
                _, score = self.minimax(
                    new_board,
                    new_reserves,
                    player,
                    opponent,
                    not max_turn,
                    curr_depth + 1,
                    max_depth,
                    alpha,
                    beta,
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

    def count_three_piece_lines(
        self,
        owners: NDArray[np.int8],
        sizes: NDArray[np.int8],
        reserves: NDArray[np.int8],
        player: int,
    ) -> int:
        cnt = 0

        for line in helpers.LINES[WIN_LENGTH]:
            # skip lines w obstacle since they cannot contribute to win
            if line in self.obstacle_lines:
                continue

            # does not have 3 pieces belonging to curr player
            if sum(owners[r, c] == player for r, c in line) != 3:
                continue

            dest = next((r, c) for r, c in line if owners[r, c] != player)
            dest_size = sizes[dest]  # empty squares have size -1

            can_place = any(
                reserves[player, size] > 0 and size > dest_size for size in range(reserves.shape[1])
            )
            if can_place:
                cnt += 1
                continue

            can_move = any(
                owners[r, c] == player and sizes[r, c] > dest_size and (r, c) not in line
                for r in range(owners.shape[0])
                for c in range(owners.shape[1])
            )
            cnt += int(can_move)

        return cnt

    def count_two_piece_lines(
        self,
        owners: NDArray[np.int8],
        sizes: NDArray[np.int8],
        reserves: NDArray[np.int8],
        player: int,
    ) -> int:
        cnt = 0

        for line in helpers.LINES[WIN_LENGTH]:
            # skip lines w obstacle since they cannot contribute to win
            if line in self.obstacle_lines:
                continue

            # does not have 2 pieces belonging to curr player
            if sum(owners[r, c] == player for r, c in line) != 2:
                continue

            target_sizes = sorted(
                (sizes[r, c] for r, c in line if owners[r, c] != player),
                reverse=True,
            )

            # each entry represents a distinct reserve or movable board piece
            available_sizes = [
                size for size in range(reserves.shape[1]) for _ in range(reserves[player, size])
            ]
            available_sizes.extend(
                sizes[r, c]
                for r in range(owners.shape[0])
                for c in range(owners.shape[1])
                if owners[r, c] == player and (r, c) not in line
            )
            available_sizes.sort(reverse=True)

            # match the two largest available pieces to the hardest targets first
            viable = len(available_sizes) >= 2 and all(
                available_sizes[i] > target_size for i, target_size in enumerate(target_sizes)
            )

            cnt += int(viable)

        return cnt

    def count_one_piece_lines(
        self,
        owners: NDArray[np.int8],
        sizes: NDArray[np.int8],
        reserves: NDArray[np.int8],
        player: int,
    ) -> int:
        cnt = 0

        for line in helpers.LINES[WIN_LENGTH]:
            # skip lines w obstacle since they cannot contribute to win
            if line in self.obstacle_lines:
                continue

            # does not have 1 piece belonging to curr player
            if sum(owners[r, c] == player for r, c in line) != 1:
                continue

            target_sizes = sorted(
                (sizes[r, c] for r, c in line if owners[r, c] != player),
                reverse=True,
            )

            # each target needs a distinct piece from outside the line
            available_sizes = [
                size for size in range(reserves.shape[1]) for _ in range(reserves[player, size])
            ]
            available_sizes.extend(
                sizes[r, c]
                for r in range(owners.shape[0])
                for c in range(owners.shape[1])
                if owners[r, c] == player and (r, c) not in line
            )
            available_sizes.sort(reverse=True)

            viable = len(available_sizes) >= 3 and all(
                available_sizes[i] > target_size for i, target_size in enumerate(target_sizes)
            )

            cnt += int(viable)

        return cnt

    def calculate_board_control(self, owners: NDArray[np.int8], player: int) -> int:
        return int(self.cell_weights[owners == player].sum())

    def eval(
        self, board: NDArray[np.int8], reserves: NDArray[np.int8], player: int, opponent: int
    ) -> float:
        self.eval_cnt += 1
        owners, sizes = helpers.top_view(board)

        if not self.board_scanned:
            self.scan_board(owners)
            self.board_scanned = True

        # compute features
        my_threes, opp_threes = (
            self.count_three_piece_lines(owners, sizes, reserves, player),
            self.count_three_piece_lines(owners, sizes, reserves, opponent),
        )
        my_twos, opp_twos = (
            self.count_two_piece_lines(owners, sizes, reserves, player),
            self.count_two_piece_lines(owners, sizes, reserves, opponent),
        )
        my_ones, opp_ones = (
            self.count_one_piece_lines(owners, sizes, reserves, player),
            self.count_one_piece_lines(owners, sizes, reserves, opponent),
        )
        my_control, opp_control = (
            self.calculate_board_control(owners, player),
            self.calculate_board_control(owners, opponent),
        )
        my_large, opp_large = reserves[player, LARGE], reserves[opponent, LARGE]
        my_medium, opp_medium = reserves[player, MEDIUM], reserves[opponent, MEDIUM]
        my_small, opp_small = reserves[player, SMALL], reserves[opponent, SMALL]

        features = np.array(
            [
                my_threes - opp_threes,
                my_twos - opp_twos,
                my_ones - opp_ones,
                my_control - opp_control,
                my_large - opp_large,
                my_medium - opp_medium,
                my_small - opp_small,
            ]
        )

        # compute eval score
        return np.dot(features, self.eval_weights)
