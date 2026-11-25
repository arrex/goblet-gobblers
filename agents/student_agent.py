import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum, auto
from math import inf, nextafter
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

import helpers
from agents.agent import Agent
from constants import BOARD_SIZE, LARGE, MEDIUM, OBSTACLE, SMALL, STEP_TIME_LIMIT, WIN_LENGTH
from helpers import Move
from store import register_agent

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BitBoardState:
    """
    Bitboard = binary representation of game state. We store 6 bit boards:
    3 per player, each one containing the configuration of goblets of each
    size on the board.

    For a given bitboard, there are 3 possible values:
        - goblet present
        - goblet absent
        - obstacle

    Thus, we need 2 bits to encode these 3 possible values. With 16 cells
    on the board, this gives us 16 * 2 = 32 bits per bitboard.

    Reserves are stored separately in integers
    """

    # bitboards
    player_1_small: int
    player_1_medium: int
    player_1_large: int
    player_2_small: int
    player_2_medium: int
    player_2_large: int

    # reserves
    player_1_small_reserve: int
    player_1_medium_reserve: int
    player_1_large_reserve: int
    player_2_small_reserve: int
    player_2_medium_reserve: int
    player_2_large_reserve: int


class BitBoardSerde:
    """
    Class to convert numpy board and reserves represetnation to binary format.
    """

    NOTHING = 0b00
    GOBLET = 0b01
    BLOCKED = 0b10

    @staticmethod
    def serialize(board: NDArray[np.int8], reserves: NDArray[np.int8]) -> BitBoardState:
        """
        Encode all size slots and reserve counts, preserving covered goblets.
        """

        # ordering: p1 small, p1 med, p1 large, p2 small, p2 med, p2 large
        layers = [0] * 6
        for cell, slots in enumerate(board.reshape(BOARD_SIZE * BOARD_SIZE, 3).tolist()):
            shift = 2 * cell

            # check any arbitrary size to find obstacle
            if slots[SMALL] == OBSTACLE:
                for field in range(len(layers)):
                    layers[field] |= BitBoardSerde.BLOCKED << shift
                continue

            for size, owner in enumerate(slots):
                if owner:
                    field = (owner - 1) * 3 + size
                    layers[field] |= BitBoardSerde.GOBLET << shift

        return BitBoardState(
            player_1_small=layers[0],
            player_1_medium=layers[1],
            player_1_large=layers[2],
            player_2_small=layers[3],
            player_2_medium=layers[4],
            player_2_large=layers[5],
            player_1_small_reserve=int(reserves[1, SMALL]),
            player_1_medium_reserve=int(reserves[1, MEDIUM]),
            player_1_large_reserve=int(reserves[1, LARGE]),
            player_2_small_reserve=int(reserves[2, SMALL]),
            player_2_medium_reserve=int(reserves[2, MEDIUM]),
            player_2_large_reserve=int(reserves[2, LARGE]),
        )


class Bound(Enum):
    EXACT = auto()
    LOWER = auto()
    UPPER = auto()


@dataclass
class TTEntry:
    move: Optional[Move]
    score: float
    bound: Bound


@dataclass(slots=True)
class CacheStats:
    lookups: int = 0
    hits: int = 0
    returns: int = 0
    promotions: int = 0
    evictions: int = 0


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
        vulnerable_threes_weight=-100,  # coverable 3-piece lines
        vulnerable_twos_weight=-20, # coverable 2-piece lines
        fixed_depth: Optional[int] = None,  # None = iterative deepening
        cutoff: Optional[float] = 0.99 * STEP_TIME_LIMIT,  # None = 0.99 * STEP_TIME_LIMIT
    ) -> None:
        """
        Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds.
        """
        self.fixed_depth = fixed_depth
        self.cutoff = cutoff

        super().__init__()
        self.name = "StudentAgent"  # do not modify name

        self.deadline = 0
        self.cutoff = 0.99 * STEP_TIME_LIMIT

        self.board_scanned = False
        self.valid_lines = []  # cache lines that don't contain obstacle
        self.cell_importance = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.eval_weights = np.array(
            [
                threes_weight,
                twos_weight,
                ones_weight,
                control_weight,
                larges_weight,
                mediums_weight,
                smalls_weight,
                vulnerable_threes_weight,
                vulnerable_twos_weight,
            ],
            dtype=float,
        )

        self.TT_CACHE_CAP = 262_144  # 2^18 entries
        self.MOVE_HINT_CACHE_CAP = 65_536  # 2^16 entries

        self.tt: OrderedDict[bytes, TTEntry] = OrderedDict()  # transposition table i.e. state cache
        self.move_hints: OrderedDict[bytes, Move] = (
            OrderedDict()
        )  # move hint cache to search moves w/ fifo eviction
        self.killer_moves: dict[int, Move] = {}  # one cutoff move per search ply

        # telemetry
        self.eval_cnt = 0
        self.tt_stats = CacheStats()
        self.hint_stats = CacheStats()

    def scan_board(self, owners: NDArray[np.int8]):
        """
        Count num of winning lines going through each cell to compute cell weights.
        Also cache which lines contain the obstacle for faster lookups.
        """

        for i, line in enumerate(helpers.LINES[WIN_LENGTH]):
            if any(owners[r, c] == OBSTACLE for r, c in line):
                continue

            self.valid_lines.append(line)

            for r, c in line:
                self.cell_importance[r, c] += 1

    def get_cache_keys(
        self, board: NDArray[np.int8], reserves: NDArray[np.int8], player: int, remaining_moves: int
    ) -> tuple[bytes, bytes]:
        """
        Build transposition and move hint cache keys in one pass.
        """

        hint_key = helpers.state_key(board, reserves, player)
        tt_key = hint_key + bytes([remaining_moves])

        return tt_key, hint_key

    def store_tt_entry(self, tt_key: bytes, entry: TTEntry) -> None:
        """
        Store a score, evicting the oldest entry when the table is full.
        """

        if len(self.tt) >= self.TT_CACHE_CAP and tt_key not in self.tt:
            self.tt_stats.evictions += 1
            self.tt.popitem(last=False)

        self.tt[tt_key] = entry

    def store_hint_entry(self, hint_key: bytes, move: Move) -> None:
        """
        Store a move hint, evicting the oldest entry when the cache is full.
        """

        if len(self.move_hints) >= self.MOVE_HINT_CACHE_CAP and hint_key not in self.move_hints:
            self.hint_stats.evictions += 1
            self.move_hints.popitem(last=False)

        self.move_hints[hint_key] = move

    def _fallback(self, board, reserves, player) -> Move:
        moves = helpers.get_valid_moves(board, reserves, player, True)
        return moves[0]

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
        # killer moves heuristic is scoped to each search ply
        self.killer_moves.clear()

        if self.fixed_depth is not None:
            self.deadline = inf  # no timeout; harness uses soft_limit=inf for these runs
            move, _ = self.minimax(
                board, reserves, player, opponent, True, 0, self.fixed_depth, -inf, inf
            )
            return move if move is not None else self._fallback(board, reserves, player)

        # use ids to search for best move
        depth_limit, best_move = 1, None
        while time.perf_counter() < self.deadline:
            try:
                candidate, score = self.minimax(
                    board, reserves, player, opponent, True, 0, depth_limit, -inf, inf
                )
            except TimeoutError:
                break

            best_move = candidate

            # found immediate winning move
            if depth_limit == 1 and score == 999_999:
                break

            depth_limit += 1

        logger.debug("Evals: %d, depth limit: %d", self.eval_cnt, depth_limit)
        logger.debug(
            "TT cache: %d/%d cumulative=%s",
            len(self.tt),
            self.TT_CACHE_CAP,
            self.tt_stats,
        )
        logger.debug(
            "Hint cache: %d/%d cumulative=%s",
            len(self.move_hints),
            self.MOVE_HINT_CACHE_CAP,
            self.hint_stats,
        )

        if best_move is None:  # timed out during depth 1
            return self._fallback(board, reserves, player)
        logger.debug("======================")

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
        # ran out of time
        if time.perf_counter() >= self.deadline:
            raise TimeoutError

        # select curr player
        curr = player if max_turn else opponent
        alpha_og, beta_og = alpha, beta

        # lookup in transposition table
        tt_key, hint_key = self.get_cache_keys(board, reserves, curr, max_depth - curr_depth)
        self.tt_stats.lookups += 1
        entry = self.tt.get(tt_key)
        if entry is not None:
            self.tt_stats.hits += 1
            if entry.bound == Bound.EXACT:
                self.tt_stats.returns += 1
                return entry.move, entry.score
            if entry.bound == Bound.LOWER:
                # if cached score >= beta, MIN already has an eq good or better choice
                # so we can return early since this branch will be pruned
                if entry.score >= beta:
                    self.tt_stats.returns += 1
                    return entry.move, entry.score

                # pre-emptively tighten ab search window
                alpha = max(alpha, entry.score)
            if entry.bound == Bound.UPPER:
                # if cached score <= alpha, MAX already has an eq good or better choice
                # so we can return early since this branch will be pruned
                if entry.score <= alpha:
                    self.tt_stats.returns += 1
                    return entry.move, entry.score

                # pre-emptively tighten ab search window
                beta = min(beta, entry.score)

        # reached max depth
        if curr_depth == max_depth:
            score = self.eval(board, reserves, player, opponent)

            # bound is exact bc score is true minimax score
            entry = TTEntry(None, score, Bound.EXACT)
            self.store_tt_entry(tt_key, entry)

            return None, score

        # select curr player
        curr = player if max_turn else opponent

        # get legal moves
        moves = helpers.get_valid_moves(board, reserves, curr, True)
        if not moves:
            return None, -inf

        # search killer move first bc a move that caused
        # cutoff somewhere else may cause cutoff here too
        killer = self.killer_moves.get(curr_depth)
        if killer is not None and killer in moves:
            moves.remove(killer)
            moves.insert(0, killer)

        # lookup in hint cache, override w tt entry if exists
        self.hint_stats.lookups += 1
        hint = self.move_hints.get(hint_key)
        move_stats = self.hint_stats
        if hint is not None:
            self.hint_stats.hits += 1
        if entry is not None and entry.move is not None:
            hint = entry.move
            move_stats = self.tt_stats
        if hint is not None and hint in moves:
            if hint != moves[0]:
                move_stats.promotions += 1
            moves.remove(hint)
            moves.insert(0, hint)

        best_score, best_move = -inf if max_turn else inf, None
        for move in moves:
            if time.perf_counter() >= self.deadline:
                raise TimeoutError

            # apply move to get new state
            new_board, new_reserves = helpers.copy_state(board, reserves)
            helpers.execute_move(new_board, new_reserves, curr, move, True)

            # check for win condition
            winner = helpers.check_winner(new_board, curr)

            # add 1 to curr depth to account for move we just played
            remaining_depth = max_depth - (curr_depth + 1)
            # compute score
            if winner == player:
                # winning earlier is better than winning later
                score = 999_999 + remaining_depth
            elif winner == opponent:
                # losing later is better than losing earlier
                score = -999_999 - remaining_depth
            else:
                # search later moves with a narrow window -> the first gets a full search
                search_alpha, search_beta = alpha, beta
                if best_move is not None:
                    # adj floats form a null window even with fractional weights
                    if max_turn:
                        search_beta = min(beta, nextafter(alpha, inf))
                    else:
                        search_alpha = max(alpha, nextafter(beta, -inf))

                _, score = self.minimax(
                    new_board,
                    new_reserves,
                    player,
                    opponent,
                    not max_turn,
                    curr_depth + 1,
                    max_depth,
                    search_alpha,
                    search_beta,
                )

                # an improvement inside the full window needs an exact search
                if best_move is not None and alpha < score < beta:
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
                # store killer move for later search in ply
                self.killer_moves[curr_depth] = move
                break

        # classify result bound type using original ab search window
        if best_score <= alpha_og:
            # upper bound = true minimax score could be lower than cached score
            flag = Bound.UPPER
        elif best_score >= beta_og:
            # lower bound = true minimax score could be higher than cached score
            flag = Bound.LOWER
        else:
            # best score found strictly between (alpha, beta)
            # exact bound = this is the true minimax score
            flag = Bound.EXACT

        entry = TTEntry(best_move, best_score, flag)
        self.store_tt_entry(tt_key, entry)
        if best_move is not None:
            self.store_hint_entry(hint_key, best_move)

        return best_move, best_score

    def count_lines(
        self,
        owners: NDArray[np.int8],
        sizes: NDArray[np.int8],
        player: int,
        opponent: int,
        reserves: NDArray[np.int8],
    ) -> Tuple[int, int, int, int, int]:
        counter = [0] * (WIN_LENGTH + 1)
        vulnerable_twos, vulnerable_threes = 0, 0

        # small pieces cannot cover anything, so no reserve is equivalent here
        opponent_max_size = SMALL
        if reserves[opponent, LARGE] > 0:
            opponent_max_size = LARGE
        elif reserves[opponent, MEDIUM] > 0:
            opponent_max_size = MEDIUM

        for line in self.valid_lines:
            count = 0
            blocked = False
            vulnerable = False

            for r, c in line:
                owner = owners[r, c]

                if owner == player:
                    count += 1
                    # opponent has piece in reserve that can cover ours
                    if not vulnerable and sizes[r, c] < opponent_max_size:
                        vulnerable = True
                # lines with opponent's large goblet cannot be won, so ignore
                elif owner == opponent and sizes[r, c] == LARGE:
                    blocked = True
                    break

            if not blocked:
                counter[count] += 1
                if vulnerable:
                    if count == 2:
                        vulnerable_twos += 1
                    elif count == 3:
                        vulnerable_threes += 1

        return counter[1], counter[2], counter[3], vulnerable_twos, vulnerable_threes

    def calculate_board_control(self, owners: NDArray[np.int8], player: int) -> int:
        return int(self.cell_importance[owners == player].sum())

    def eval(
        self, board: NDArray[np.int8], reserves: NDArray[np.int8], player: int, opponent: int
    ) -> float:
        self.eval_cnt += 1
        owners, sizes = helpers.top_view(board)

        if not self.board_scanned:
            self.scan_board(owners)
            self.board_scanned = True

        # compute features
        my_ones, my_twos, my_threes, my_vulnerable_twos, my_vulnerable_threes = self.count_lines(
            owners, sizes, player, opponent, reserves
        )
        opp_ones, opp_twos, opp_threes, opp_vulnerable_twos, opp_vulnerable_threes = (
            self.count_lines(owners, sizes, opponent, player, reserves)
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
                my_vulnerable_threes - opp_vulnerable_threes,
                my_vulnerable_twos - opp_vulnerable_twos,
            ]
        )

        # compute eval score
        return np.dot(features, self.eval_weights)
