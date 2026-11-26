import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum, auto
from math import inf, nextafter
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

import constants
import helpers
from agents.agent import Agent
from constants import BOARD_SIZE, EMPTY, LARGE, MEDIUM, OBSTACLE, SMALL, STEP_TIME_LIMIT, WIN_LENGTH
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

    Reserves are stored separately in integers. my_/opp_ always refer
    to the root player's perspective, even during the opponent's search turn.
    """

    # bitboards
    my_small: int
    my_medium: int
    my_large: int
    opp_small: int
    opp_medium: int
    opp_large: int

    # reserves
    my_small_reserve: int
    my_medium_reserve: int
    my_large_reserve: int
    opp_small_reserve: int
    opp_medium_reserve: int
    opp_large_reserve: int

    def top_view(self, player: bool) -> int:
        """
        Returns top view of bitboard state. Similar to helpers.top_view().
        """

        my_small, my_medium, my_large = self.visible_layers(player)
        return my_small | my_medium | my_large

    def visible_layers(self, player: bool) -> tuple[int, int, int]:
        """
        Returns visible (small, medium, large) masks for the selected player.
        """

        all_large = self.my_large | self.opp_large
        all_medium = self.my_medium | self.opp_medium

        if player:
            my_small_layer, my_medium_layer, my_large_layer = self.my_small, self.my_medium, self.my_large
        else:
            my_small_layer, my_medium_layer, my_large_layer = (
                self.opp_small, self.opp_medium, self.opp_large
            )

        return (
            # small goblets only visible if not larger (large or med) goblets covering it
            my_small_layer & BitBoardSerde.GOBLET_MASK & ~(all_large | all_medium),
            # med goblets only visible if no larger (large) goblets covering it
            my_medium_layer & BitBoardSerde.GOBLET_MASK & ~all_large,
            # large goblets always visible
            my_large_layer & BitBoardSerde.GOBLET_MASK,
        )

    def get_valid_moves(self, player: bool, allow_moves: Optional[bool] = None) -> list[Move]:
        """
        Mirror helpers.get_valid_moves() but for bitboard state. I hope this implementation is
        accurate...
        """

        if allow_moves is None:
            allow_moves = constants.ALLOW_MOVES

        obstacles = (self.my_small >> 1) & BitBoardSerde.GOBLET_MASK
        available_cells = BitBoardSerde.GOBLET_MASK & ~obstacles
        all_small = (self.my_small | self.opp_small) & BitBoardSerde.GOBLET_MASK
        all_medium = (self.my_medium | self.opp_medium) & BitBoardSerde.GOBLET_MASK
        all_large = (self.my_large | self.opp_large) & BitBoardSerde.GOBLET_MASK

        destinations: list[list[tuple[int, int]]] = []
        for dest_mask in [
            # dest must have no goblet of the moving size or larger
            available_cells & ~(all_small | all_medium | all_large),
            available_cells & ~(all_medium | all_large),
            available_cells & ~all_large,
        ]:
            cells = []
            while dest_mask:
                # find LSB -> leads us to first destination cell when scanning LSB to MSB
                # same trick used in fenwick trees :)
                cell_bit = dest_mask & -dest_mask
                # div by 2 bc 2-bit segments
                cell = (cell_bit.bit_length() - 1) // 2
                cells.append(BitBoardSerde.CELLS[cell])
                # remove destination from mask
                dest_mask ^= cell_bit
            destinations.append(cells)

        if player:
            my_reserves = (
                self.my_small_reserve, self.my_medium_reserve, self.my_large_reserve
            )
        else:
            my_reserves = (
                self.opp_small_reserve, self.opp_medium_reserve, self.opp_large_reserve
            )

        moves: list[Move] = []
        for size in (SMALL, MEDIUM, LARGE):
            if my_reserves[size] <= 0:
                continue

            for dest in destinations[size]:
                moves.append(Move._unchecked(None, dest, size))

        if not allow_moves:
            return moves

        my_small, my_medium, my_large = self.visible_layers(player)
        sources = my_small | my_medium | my_large
        while sources:
            source_bit = sources & -sources
            cell = (source_bit.bit_length() - 1) // 2
            src = BitBoardSerde.CELLS[cell]

            if my_large & source_bit:
                size = LARGE
            elif my_medium & source_bit:
                size = MEDIUM
            else:
                size = SMALL

            # the source is already excluded: its top piece is not smaller than itself.
            for dest in destinations[size]:
                moves.append(Move._unchecked(src, dest, size))
            sources ^= source_bit

        return moves

    def do_move(self, move: Move, player_turn: bool) -> "BitBoardState":
        """
        Return bitboard state after performing a game move. Prevents seralization at each search
        step. We just carry bitboards throughout entire search.
        """

        layers = [
            self.my_small,
            self.my_medium,
            self.my_large,
            self.opp_small,
            self.opp_medium,
            self.opp_large,
        ]
        reserves = [
            self.my_small_reserve,
            self.my_medium_reserve,
            self.my_large_reserve,
            self.opp_small_reserve,
            self.opp_medium_reserve,
            self.opp_large_reserve,
        ]

        match (player_turn, move.size):
            case (True, constants.SMALL):
                field = 0
            case (True, constants.MEDIUM):
                field = 1
            case (True, constants.LARGE):
                field = 2
            case (False, constants.SMALL):
                field = 3
            case (False, constants.MEDIUM):
                field = 4
            case (False, constants.LARGE):
                field = 5
            case _:
                raise ValueError(f"Invalid piece size: {move.size}")

        if move.src is None:
            reserves[field] -= 1
        else:
            row, col = move.src
            layers[field] &= ~(0b01 << (2 * (row * BOARD_SIZE + col)))

        row, col = move.dest
        layers[field] |= 0b01 << (2 * (row * BOARD_SIZE + col))

        return BitBoardState(*layers, *reserves)


class BitBoardSerde:
    """
    Class to convert numpy board and reserves represetnation to binary format.
    """

    NOTHING = 0b00
    GOBLET = 0b01
    BLOCKED = 0b10
    # mask to find cells with goblets -> 0b01010101... (repeat 01 for each cell on board)
    GOBLET_MASK = sum(0b01 << (2 * cell) for cell in range(BOARD_SIZE * BOARD_SIZE))
    # store bit masks for all possible winning lines
    WINNING_LINES = [
        sum(0b01 << (2 * (row * BOARD_SIZE + col)) for row, col in line)
        for line in helpers.LINES[WIN_LENGTH]
    ]
    CELLS = [(row, col) for row in range(BOARD_SIZE) for col in range(BOARD_SIZE)]

    @staticmethod
    def serialize(
        board: NDArray[np.int8], reserves: NDArray[np.int8], player: int, opponent: int
    ) -> BitBoardState:
        """
        Encode all size slots and reserve counts.
        """

        # Ordering: player small/medium/large, then opponent small/medium/large.
        layers = [0] * 6
        for cell, slots in enumerate(board.reshape(BOARD_SIZE * BOARD_SIZE, 3).tolist()):
            shift = 2 * cell

            # check any arbitrary size to find obstacle
            if slots[SMALL] == OBSTACLE:
                for field in range(len(layers)):
                    layers[field] |= BitBoardSerde.BLOCKED << shift
                continue

            for size, owner in enumerate(slots):
                if owner == player:
                    layers[size] |= BitBoardSerde.GOBLET << shift
                elif owner == opponent:
                    layers[3 + size] |= BitBoardSerde.GOBLET << shift

        return BitBoardState(
            my_small=layers[0],
            my_medium=layers[1],
            my_large=layers[2],
            opp_small=layers[3],
            opp_medium=layers[4],
            opp_large=layers[5],
            my_small_reserve=int(reserves[player, SMALL]),
            my_medium_reserve=int(reserves[player, MEDIUM]),
            my_large_reserve=int(reserves[player, LARGE]),
            opp_small_reserve=int(reserves[opponent, SMALL]),
            opp_medium_reserve=int(reserves[opponent, MEDIUM]),
            opp_large_reserve=int(reserves[opponent, LARGE]),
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
        vulnerable_twos_weight=-20,  # coverable 2-piece lines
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
        self.valid_lines: list[int] = []  # 2-bit cell masks excluding obstacle lines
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

    def scan_board(self, state: BitBoardState) -> None:
        """
        Cache winning-line bit masks that don't include the line w the obstacle.
        """

        # goblet = 01, obstacle = 10
        #
        # logical shift right to make obstacle's high bit go into low bit
        # and goblet low bit into prev cell's high bit pos
        #
        # then, can use goblet mask (on low bits) to find obstacle
        obstacles = (state.my_small >> 1) & BitBoardSerde.GOBLET_MASK

        self.valid_lines = []
        # winning lines = all possible lines
        # valid lines = lines excluding obstacle
        for mask in BitBoardSerde.WINNING_LINES:
            if not mask & obstacles:
                self.valid_lines.append(mask)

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

    def do_move(
        self, board: NDArray[np.int8], reserves: NDArray[np.int8], player: int, move: Move
    ) -> None:
        """
        Mutate state using move that we know is legal. Same impl as helpers.execute_move()
        but without all the validation checks.
        """

        if move.src is None:
            reserves[player, move.size] -= 1
        else:
            row, col = move.src
            board[row, col, move.size] = EMPTY

        row, col = move.dest
        board[row, col, move.size] = player

    def check_winner(
        self, state: BitBoardState, player: int, opponent: int, player_moved: bool
    ) -> int:
        """
        Check top view bitboards, giving an uncovered opponent win priority.
        """

        my_top_view = state.top_view(True)
        opp_top_view = state.top_view(False)

        # game state explicitly encodes ownership, but the current "player" swaps between
        # player and opponent, so this helps determine who the protagonist i.e. the mover
        # currently is
        mover_top_view = my_top_view if player_moved else opp_top_view
        other_top_view = opp_top_view if player_moved else my_top_view
        last_mover = player if player_moved else opponent
        other_player = opponent if player_moved else player

        # check all opp lines first even if the mover also completed a line bc
        # uncovering opp line leads to loss
        for line in BitBoardSerde.WINNING_LINES:
            if other_top_view & line == line:
                return other_player
        for line in BitBoardSerde.WINNING_LINES:
            if mover_top_view & line == line:
                return last_mover

        return 0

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

        bitboard_state = BitBoardSerde.serialize(board, reserves, player, opponent)

        if self.fixed_depth is not None:
            self.deadline = inf  # no timeout; harness uses soft_limit=inf for these runs
            move, _ = self.minimax(
                board, reserves, player, opponent, True, 0, self.fixed_depth, -inf, inf, bitboard_state
            )
            return move if move is not None else self._fallback(board, reserves, player)

        # use ids to search for best move
        depth_limit, best_move = 1, None
        while time.perf_counter() < self.deadline:
            try:
                candidate, score = self.minimax(
                    board, reserves, player, opponent, True, 0, depth_limit, -inf, inf, bitboard_state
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
        state: BitBoardState,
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
            score = self.eval(state)

            # bound is exact bc score is true minimax score
            entry = TTEntry(None, score, Bound.EXACT)
            self.store_tt_entry(tt_key, entry)

            return None, score

        # select curr player
        curr = player if max_turn else opponent

        # get legal moves
        moves = state.get_valid_moves(player=max_turn, allow_moves=True)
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
            self.do_move(new_board, new_reserves, curr, move)
            new_bitboard_state = state.do_move(move, player_turn=max_turn)

            # check for win condition
            winner = self.check_winner(new_bitboard_state, player, opponent, player_moved=max_turn)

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
                    new_bitboard_state,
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
                        new_bitboard_state,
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
        self, my_top_view: int, my_vulnerable_top_view: int, opp_large: int
    ) -> tuple[int, int, int, int, int, int]:
        """
        Count line features and control from visible-piece masks.

        Player top view = bitboard state encoding top view of player's
            pieces on the board

        Player vulnerable top view = bitboard state encoding vulnerable
            pieces (ones that can be covered by opp pieces in reserve)

        Opponent large = bitboard state marking cells containing enemy
            large pieces
        """

        counter = [0] * (WIN_LENGTH + 1)
        vulnerable_twos = vulnerable_threes = 0
        control = 0

        for line in self.valid_lines:
            # goblet = 01 -> count 1 bits
            cnt = (my_top_view & line).bit_count()

            # control includes every valid line, even yone blocked by an enemy large
            # piece on 3 valid lines contributes 3 times
            # piece on 2 valid lines contributes twice
            # piece on 1 valid line contributes only once
            control += cnt

            # cannot win w opponent large blocking line
            if opp_large & line:
                continue

            counter[cnt] += 1

            # check if there is at least one vulnerable piece in curr line
            vulnerable_cnt = (my_vulnerable_top_view & line).bit_count()
            if vulnerable_cnt > 0:
                if cnt == 2:
                    vulnerable_twos += 1
                elif cnt == 3:
                    vulnerable_threes += 1

        return counter[1], counter[2], counter[3], vulnerable_twos, vulnerable_threes, control

    def eval(self, state: BitBoardState) -> float:
        self.eval_cnt += 1

        if not self.board_scanned:
            self.scan_board(state)
            self.board_scanned = True

        my_small, my_medium, my_large = state.visible_layers(True)
        opp_small, opp_medium, opp_large = state.visible_layers(False)

        my_reserves = (
            state.my_small_reserve,
            state.my_medium_reserve,
            state.my_large_reserve,
        )
        opp_reserves = (
            state.opp_small_reserve,
            state.opp_medium_reserve,
            state.opp_large_reserve,
        )

        # vulnerable pieces on board considers only larger pieces in adversary's reserve
        my_vulnerable = 0
        if opp_reserves[LARGE] > 0:
            my_vulnerable = my_small | my_medium
        elif opp_reserves[MEDIUM] > 0:
            my_vulnerable = my_small

        opp_vulnerable = 0
        if my_reserves[LARGE] > 0:
            opp_vulnerable = opp_small | opp_medium
        elif my_reserves[MEDIUM] > 0:
            opp_vulnerable = opp_small

        my_ones, my_twos, my_threes, my_vulnerable_twos, my_vulnerable_threes, my_control = (
            self.count_lines(
                my_top_view=my_small | my_medium | my_large,
                my_vulnerable_top_view=my_vulnerable,
                opp_large=opp_large,
            )
        )
        opp_ones, opp_twos, opp_threes, opp_vulnerable_twos, opp_vulnerable_threes, opp_control = (
            self.count_lines(
                my_top_view=opp_small | opp_medium | opp_large,
                my_vulnerable_top_view=opp_vulnerable,
                opp_large=my_large,
            )
        )

        features = np.array(
            [
                my_threes - opp_threes,
                my_twos - opp_twos,
                my_ones - opp_ones,
                my_control - opp_control,
                my_reserves[LARGE] - opp_reserves[LARGE],
                my_reserves[MEDIUM] - opp_reserves[MEDIUM],
                my_reserves[SMALL] - opp_reserves[SMALL],
                my_vulnerable_threes - opp_vulnerable_threes,
                my_vulnerable_twos - opp_vulnerable_twos,
            ]
        )
        return np.dot(features, self.eval_weights)
