"""Bitboard PVS with guarded late move reductions and ordinary move history.

Independent backtest snapshot. Tactical moves and preferred moves retain full
depth; improvements from reduced searches are verified at full depth.
"""

import gc
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum, auto
from math import inf, nextafter
from struct import pack
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

import constants
import helpers
from agents.agent import Agent
from constants import BOARD_SIZE, LARGE, MEDIUM, OBSTACLE, SMALL, STEP_TIME_LIMIT, WIN_LENGTH
from helpers import Move
from store import register_agent


@dataclass(slots=True)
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

    def top_view(self) -> tuple[int, int]:
        """
        Returns (my, opponent) top views of bitboard state.
        """

        mask = BitBoardCodec.GOBLET_MASK

        all_large = self.my_large | self.opp_large
        all_medium = self.my_medium | self.opp_medium

        medium_visible = mask & ~all_large
        small_visible = medium_visible & ~all_medium

        return (
            (self.my_large & mask)
            | (self.my_medium & medium_visible)
            | (self.my_small & small_visible),
            (self.opp_large & mask)
            | (self.opp_medium & medium_visible)
            | (self.opp_small & small_visible),
        )

    def visible_layers(self) -> tuple[int, int, int, int, int, int]:
        """
        Returns visible (small, medium, large) masks for both players.
        """

        all_large = self.my_large | self.opp_large
        all_medium = self.my_medium | self.opp_medium

        return (
            # small goblets only visible if not larger (large or med) goblets covering it
            self.my_small & BitBoardCodec.GOBLET_MASK & ~(all_large | all_medium),
            # med goblets only visible if no larger (large) goblets covering it
            self.my_medium & BitBoardCodec.GOBLET_MASK & ~all_large,
            # large goblets always visible
            self.my_large & BitBoardCodec.GOBLET_MASK,
            # do the same for opponent
            self.opp_small & BitBoardCodec.GOBLET_MASK & ~(all_large | all_medium),
            self.opp_medium & BitBoardCodec.GOBLET_MASK & ~all_large,
            self.opp_large & BitBoardCodec.GOBLET_MASK,
        )

    def get_valid_moves(
        self,
        player: bool,
        bitboard_index: dict[int, "BitboardIndexEntry"],
        move_library: dict[Tuple[Optional[Tuple[int, int]], Tuple[int, int], int], Move],
        allow_moves: Optional[bool] = None,
    ) -> list[Move]:
        """
        Mirror helpers.get_valid_moves() but for bitboard state. I hope this implementation is
        accurate...
        """

        if allow_moves is None:
            allow_moves = constants.ALLOW_MOVES

        obstacles = (self.my_small >> 1) & BitBoardCodec.GOBLET_MASK
        available_cells = BitBoardCodec.GOBLET_MASK & ~obstacles
        all_small = (self.my_small | self.opp_small) & BitBoardCodec.GOBLET_MASK
        all_medium = (self.my_medium | self.opp_medium) & BitBoardCodec.GOBLET_MASK
        all_large = (self.my_large | self.opp_large) & BitBoardCodec.GOBLET_MASK

        destination_masks = (
            # dest must have no goblet of the moving size or larger
            available_cells & ~(all_small | all_medium | all_large),
            available_cells & ~(all_medium | all_large),
            available_cells & ~all_large,
        )
        destinations = [bitboard_index[mask].cells for mask in destination_masks]

        if player:
            my_reserves = (self.my_small_reserve, self.my_medium_reserve, self.my_large_reserve)
        else:
            my_reserves = (self.opp_small_reserve, self.opp_medium_reserve, self.opp_large_reserve)

        moves: list[Move] = []
        for size in (SMALL, MEDIUM, LARGE):
            if my_reserves[size] <= 0:
                continue

            for dest in destinations[size]:
                moves.append(move_library[(None, dest, size)])

        if not allow_moves:
            return moves

        my_small, my_medium, my_large, opp_small, opp_medium, opp_large = self.visible_layers()

        # seat swap between min and max
        if not player:
            my_small, my_medium, my_large = opp_small, opp_medium, opp_large

        sources = my_small | my_medium | my_large

        while sources:
            source_bit = sources & -sources
            cell = (source_bit.bit_length() - 1) // 2
            src = BitBoardCodec.CELLS[cell]

            if my_large & source_bit:
                size = LARGE
            elif my_medium & source_bit:
                size = MEDIUM
            else:
                size = SMALL

            # the source is already excluded: its top piece is not smaller than itself.
            for dest in destinations[size]:
                moves.append(move_library[(src, dest, size)])
            sources ^= source_bit

        return moves

    def do_move(self, move: Move, player_turn: bool) -> "BitBoardState":
        """
        Return bitboard state after performing a game move. Prevents seralization at each search
        step. We just carry bitboards throughout entire search.
        """

        # extract previous state
        my_small = self.my_small
        my_medium = self.my_medium
        my_large = self.my_large
        opp_small = self.opp_small
        opp_medium = self.opp_medium
        opp_large = self.opp_large
        my_small_reserve = self.my_small_reserve
        my_medium_reserve = self.my_medium_reserve
        my_large_reserve = self.my_large_reserve
        opp_small_reserve = self.opp_small_reserve
        opp_medium_reserve = self.opp_medium_reserve
        opp_large_reserve = self.opp_large_reserve

        # extract move data
        from_reserve = move.src is None
        source_mask = -1

        if move.src is not None:
            # if goblet moved from board, then flip 2-bit segment in mask to clear goblet
            row, col = move.src
            source_mask = ~(0b01 << (2 * (row * BOARD_SIZE + col)))

        row, col = move.dest
        dest_bit = 0b01 << (2 * (row * BOARD_SIZE + col))

        # update bitboard in proper layer
        if player_turn:
            if move.size == SMALL:
                my_small = (my_small & source_mask) | dest_bit
                my_small_reserve -= from_reserve
            elif move.size == MEDIUM:
                my_medium = (my_medium & source_mask) | dest_bit
                my_medium_reserve -= from_reserve
            elif move.size == LARGE:
                my_large = (my_large & source_mask) | dest_bit
                my_large_reserve -= from_reserve
            else:
                raise ValueError(f"Invalid piece size: {move.size}")
        else:
            if move.size == SMALL:
                opp_small = (opp_small & source_mask) | dest_bit
                opp_small_reserve -= from_reserve
            elif move.size == MEDIUM:
                opp_medium = (opp_medium & source_mask) | dest_bit
                opp_medium_reserve -= from_reserve
            elif move.size == LARGE:
                opp_large = (opp_large & source_mask) | dest_bit
                opp_large_reserve -= from_reserve
            else:
                raise ValueError(f"Invalid piece size: {move.size}")

        return BitBoardState(
            my_small,
            my_medium,
            my_large,
            opp_small,
            opp_medium,
            opp_large,
            my_small_reserve,
            my_medium_reserve,
            my_large_reserve,
            opp_small_reserve,
            opp_medium_reserve,
            opp_large_reserve,
        )


class BitBoardCodec:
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
                    layers[field] |= BitBoardCodec.BLOCKED << shift
                continue

            for size, owner in enumerate(slots):
                if owner == player:
                    layers[size] |= BitBoardCodec.GOBLET << shift
                elif owner == opponent:
                    layers[3 + size] |= BitBoardCodec.GOBLET << shift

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


@dataclass(slots=True)
class TTEntry:
    move: Optional[Move]
    depth: int
    score: float
    bound: Bound


@dataclass(slots=True)
class CacheStats:
    lookups: int = 0
    hits: int = 0
    depth_hits: int = 0
    returns: int = 0
    promotions: int = 0
    evictions: int = 0


@dataclass(frozen=True, slots=True)
class BitboardIndexEntry:
    """
    Entry storing line features and occupied cell coordinates for a given bitboard.

    We have 10 winning lines on a 4x4 board (without obstacles), so we use lower
    10 bits of each int for `ones`, `twos`, `threes`, `fours`.

    Lines ordering is encoded by order in which _build_lines() returns lines in
    helpers.py. The ordering is same, so it's already standardized across each
    feature.

    Touched = which lines contain at least one piece given bitboard. Encodes same
    line ordering as _build_lines() from helpers.py. We use this to as a bit mask
    to compute for e.g. "how many lines contain a large piece from the opponent?":

    num_lines = state[opp_large].touched.bit_count()

    Control = unary encoding of each line. This means each line gets 4 bits. With
    4 cells per line and 10 lines, that means 40 bits total. We use this to
    efficiently compute control score:

    control_score = control.bit_count()

    Goblets contributing to 2 or 3 lines will be counted 2 or 3 times respectively
    which models the idea that if a goblet contributes to many winning lines, then
    it should be rewarded more.
    """

    # features
    # lines w 1 piece
    ones: int  # 10 bits
    # lines w 2 pieces
    twos: int  # 10 bits
    # lines w 3 pieces
    threes: int  # 10 bits
    # lines w 4 pieces
    fours: int  # 10 bits
    # lines containing at least one piece
    touched: int  # 10 bits
    # lines w at least one piece outside the line
    elsewhere: int  # 10 bits
    # 4-segment per line bitmask marking occupancy count
    control: int  # 40 bits

    # occupied cells
    cells: list[Tuple[int, int]]  # occupied cells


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
    ) -> None:
        """
        Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds.
        """

        # disable garbage collection
        gc.disable()

        super().__init__()
        self.name = "StudentAgent"  # do not modify name

        self.logger = logging.getLogger(__name__)

        self.deadline = 0
        self.cutoff = 0.95 * STEP_TIME_LIMIT  # give 100 ms of headroom

        self.board_scanned = False
        self.valid_line_bits = 0  # which lines are not blocked by obstacle
        self.valid_control_bits = 0  # '1111' segment if line not blocked by obstacle, else '0000'
        self.eval_weights = [
            float(weight)
            for weight in (
                threes_weight,
                twos_weight,
                ones_weight,
                control_weight,
                larges_weight,
                mediums_weight,
                smalls_weight,
                vulnerable_threes_weight,
                vulnerable_twos_weight,
            )
        ]

        self.TT_CACHE_CAP = 262_144

        # transposition table i.e. state cache
        self.tt: OrderedDict[bytes, TTEntry] = OrderedDict()
        # key = curr depth, val = 4 killer moves
        self.killer_moves: dict[int, list[Move]] = {}
        # one dict for max player, one for min player -> val = dict = maps move to cutoff freq
        self.history: dict[bool, dict[tuple, int]] = {True: {}, False: {}}
        # index every possible player bitboard state and calculate values of features
        #
        # this is to spend some of the 30s budget upon init to do work, so when we are actually playing
        # the game, our agent can simply lookup in this table and get the values of all the features
        # in constant time
        #
        # challenge: at this point, we have no idea where the obstacle on the board is, so our feature
        # line bit masks presume no obstacle. this is where self.valid_line_bits & self.valid_control_bits
        # come in.
        self.bitboard_index: dict[int, BitboardIndexEntry] = {}
        self.init_bitboard_index()
        # index all possible move instances for fast lookups
        self.move_library: dict[Tuple[Optional[Tuple[int, int]], Tuple[int, int], int], Move] = {}
        self.init_move_library()

        # telemetry
        self.eval_cnt = 0
        self.tt_stats = CacheStats()

    def init_move_library(self) -> None:
        """
        Store all possible moves keyed on (source, destination, size).
        """

        for src in [None] + BitBoardCodec.CELLS:
            for dest in BitBoardCodec.CELLS:
                if src == dest:
                    continue

                for size in (SMALL, MEDIUM, LARGE):
                    self.move_library[(src, dest, size)] = Move._unchecked(src, dest, size)

    def init_bitboard_index(self) -> None:
        start = time.perf_counter()

        # encode:
        # - line
        # - bitmask identifying line for line-packed features (ones, twos, threes, fours, touched)
        # - start bit for control segment of curr line
        indexed_lines = [
            (line, 1 << index, 4 * index) for index, line in enumerate(BitBoardCodec.WINNING_LINES)
        ]

        for mask in range(2 ** (BOARD_SIZE * BOARD_SIZE)):
            # store occupied cells
            cells = []

            # generate bitboard
            # mask tells us which cells to occupy -> 1 = goblet, 0 = empty
            bitboard = 0
            for cell in range(BOARD_SIZE * BOARD_SIZE):
                occupied = (mask >> cell) & 1
                bitboard |= occupied << (2 * cell)

                if occupied:
                    cells.append(BitBoardCodec.CELLS[cell])

            # compute feature counts for given bitboard
            counts = [0] * (BOARD_SIZE + 1)  # so we can treat as 1-indexed
            touched = control = elsewhere = 0

            for line, line_bit, control_mask_shift in indexed_lines:
                count = (bitboard & line).bit_count()

                # clear curr line, check if there is a piece elsewhere
                if bitboard & ~line:
                    elsewhere |= line_bit

                if count > 0:
                    counts[count] |= line_bit
                    touched |= line_bit

                # control mask does not care about positioning, only about count
                # e.g. cnt = 4 -> 1 << 4 = 0b10000 -> sub 1 -> 0b1111 so bit_count() returns 4
                control |= ((1 << count) - 1) << control_mask_shift

            self.bitboard_index[bitboard] = BitboardIndexEntry(
                counts[1],
                counts[2],
                counts[3],
                counts[4],
                touched,
                elsewhere,
                control,
                cells,
            )

        self.logger.debug("Filled bitboard index in %.3f s", time.perf_counter() - start)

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
        obstacles = (state.my_small >> 1) & BitBoardCodec.GOBLET_MASK

        self.valid_line_bits = 0
        self.valid_control_bits = 0

        # winning lines = all possible lines
        # valid lines = lines excluding obstacle
        for index, mask in enumerate(BitBoardCodec.WINNING_LINES):
            if not mask & obstacles:
                self.valid_line_bits |= 1 << index
                self.valid_control_bits |= 0xF << (4 * index)

    def get_cache_key(self, state: BitBoardState, player: int, max_turn: bool) -> bytes:
        """
        Encode the position and side to move. Search depth is stored in the entry.
        """

        # < = little endian encoding scheme, 6I = 6 uint32's, 8B = 8 uint8's
        key = pack(
            "<6I8B",
            state.my_small,
            state.my_medium,
            state.my_large,
            state.opp_small,
            state.opp_medium,
            state.opp_large,
            state.my_small_reserve,
            state.my_medium_reserve,
            state.my_large_reserve,
            state.opp_small_reserve,
            state.opp_medium_reserve,
            state.opp_large_reserve,
            player,
            max_turn,
        )

        return key

    def store_tt_entry(self, tt_key: bytes, entry: TTEntry) -> None:
        """
        Keep the deepest result for a position. Evict oldest when full.
        """

        prev = self.tt.get(tt_key)

        if prev is not None and prev.depth > entry.depth:
            return

        if len(self.tt) >= self.TT_CACHE_CAP and prev is None:
            self.tt_stats.evictions += 1
            self.tt.popitem(last=False)

        self.tt[tt_key] = entry

    def _fallback(self, board, reserves, player) -> Move:
        """
        This method should never be needed in theory.
        """

        moves = helpers.get_valid_moves(board, reserves, player, True)
        return moves[0]

    def check_winner(
        self, state: BitBoardState, player: int, opponent: int, player_moved: bool
    ) -> int:
        """
        Check top view bitboards, giving an uncovered opponent win priority.
        """

        my_top_view, opp_top_view = state.top_view()

        # game state explicitly encodes ownership, but the current "player" swaps between
        # player and opponent, so this helps determine who the protagonist i.e. the mover
        # currently is
        mover_top_view = my_top_view if player_moved else opp_top_view
        other_top_view = opp_top_view if player_moved else my_top_view
        last_mover = player if player_moved else opponent
        other_player = opponent if player_moved else player

        # check all opp lines first even if the mover also completed a line bc
        # uncovering opp line leads to loss
        other_features = self.bitboard_index[other_top_view]
        mover_features = self.bitboard_index[mover_top_view]

        # support 3 length wins for experimentation
        other_wins = other_features.fours if WIN_LENGTH == 4 else other_features.threes
        mover_wins = mover_features.fours if WIN_LENGTH == 4 else mover_features.threes

        if other_wins:
            return other_player
        if mover_wins:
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
        # reset move ordering heuristics each turn
        self.killer_moves.clear()
        # clear history table
        self.history[True].clear()
        self.history[False].clear()

        # perform garbage collection at beginning of each turn to not disrupt search
        # if we allow gc during search, we run the risk of a soft timeout
        # running gc explicitly gives us granular control
        gc.collect()

        bitboard_state = BitBoardCodec.serialize(board, reserves, player, opponent)

        # use ids to search for best move
        depth_limit, best_move = 1, None
        while time.perf_counter() < self.deadline:
            try:
                candidate, score = self.minimax(
                    player, opponent, True, 0, depth_limit, -inf, inf, bitboard_state
                )
            except TimeoutError:
                break

            best_move = candidate

            # found immediate winning move
            if depth_limit == 1 and score == 999_999:
                break

            depth_limit += 1

        self.logger.debug("Evals: %d, depth limit: %d", self.eval_cnt, depth_limit)
        self.logger.debug(
            "TT cache: %d/%d cumulative=%s",
            len(self.tt),
            self.TT_CACHE_CAP,
            self.tt_stats,
        )

        if best_move is None:  # timed out during depth 1
            return self._fallback(board, reserves, player)
        self.logger.debug("======================")

        return best_move

    def minimax(
        self,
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

        alpha_og, beta_og = alpha, beta

        # lookup in transposition table
        depth_left = max_depth - curr_depth
        tt_key = self.get_cache_key(state, player, max_turn)

        self.tt_stats.lookups += 1

        entry = self.tt.get(tt_key)
        if entry is not None:
            self.tt_stats.hits += 1

        # look at tt entry bound only if depth matches
        if entry is not None and entry.depth == depth_left:
            self.tt_stats.depth_hits += 1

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

            if time.perf_counter() >= self.deadline:
                raise TimeoutError

            # bound is exact bc score is true minimax score
            entry = TTEntry(None, depth_left, score, Bound.EXACT)
            self.store_tt_entry(tt_key, entry)

            return None, score

        # get legal moves
        moves = state.get_valid_moves(
            player=max_turn,
            allow_moves=True,
            bitboard_index=self.bitboard_index,
            move_library=self.move_library,
        )
        if not moves:
            return None, -inf

        # tt hint first, then newest killers, then history-ranked remaining moves
        killers = self.killer_moves.get(curr_depth, [])
        hint = entry.move if entry is not None else None

        remaining = moves
        if killers or hint is not None:
            killer_moves = dict.fromkeys((m.src, m.dest, m.size) for m in killers)

            hint_key = (hint.src, hint.dest, hint.size) if hint is not None else None
            hint_move = None

            remaining = []

            # scan legal moves once, matching by source, destination and size
            for move in moves:
                key = (move.src, move.dest, move.size)
                is_hint = key == hint_key

                if is_hint:
                    hint_move = move
                if key in killer_moves:
                    killer_moves[key] = move
                elif not is_hint:
                    remaining.append(move)

            # dict order keeps killers newest first and skips dupes
            legal_killers = [move for move in killer_moves.values() if move is not None]

            if hint_move is not None:
                # promotions count whether the hint moves ahead of the first killer
                first_move = legal_killers[0] if legal_killers else moves[0]

                if hint_move != first_move:
                    self.tt_stats.promotions += 1

                moves = [hint_move] + [move for move in legal_killers if move is not hint_move]
            else:
                moves = legal_killers
        else:
            moves = []

        # sort remaining moves by history (moves that have generated more cutoffs are ranked higher)
        history = self.history[max_turn]
        # with 1 ply left, only need win check & eval
        if history and depth_left > 1:
            remaining.sort(
                key=lambda move: history.get((move.src, move.dest, move.size), 0), reverse=True
            )
        # TT hints and killers always receive the full search depth.
        preferred_count = len(moves)
        moves += remaining

        reduce_quiet_moves = depth_left >= 3
        if reduce_quiet_moves:
            my_top, opp_top = state.top_view()
            my_features = self.bitboard_index[my_top]
            opp_features = self.bitboard_index[opp_top]
            threats = (
                my_features.threes | opp_features.threes
                if WIN_LENGTH == 4
                else my_features.twos | opp_features.twos
            )
            # Search every defense at full depth when either side is near a win.
            reduce_quiet_moves = not threats
            other_top = opp_top if max_turn else my_top

        best_score, best_move = -inf if max_turn else inf, None
        for move_index, move in enumerate(moves):
            if time.perf_counter() >= self.deadline:
                raise TimeoutError

            # apply move to get new state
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
            elif depth_left == 1:
                # child is a leaf node -> skip recursion overhead
                score = self.eval(new_bitboard_state)
            else:
                # search later moves with a narrow window -> the first gets a full search
                search_alpha, search_beta = alpha, beta
                if best_move is not None:
                    # adj floats form a null window even with fractional weights
                    if max_turn:
                        search_beta = min(beta, nextafter(alpha, inf))
                    else:
                        search_alpha = max(alpha, nextafter(beta, -inf))

                reduce = False
                if reduce_quiet_moves and move_index >= max(4, preferred_count):
                    child_my_top, child_opp_top = new_bitboard_state.top_view()
                    child_other_top = child_opp_top if max_turn else child_my_top
                    mover_top = child_my_top if max_turn else child_opp_top
                    mover_features = self.bitboard_index[mover_top]
                    creates_threat = (
                        mover_features.threes if WIN_LENGTH == 4 else mover_features.twos
                    )
                    # Covering or uncovering an enemy piece is tactical, as is
                    # creating a near-winning line. Only reduce the other moves.
                    reduce = child_other_top == other_top and not creates_threat

                _, score = self.minimax(
                    player,
                    opponent,
                    not max_turn,
                    curr_depth + 1,
                    max_depth - int(reduce),
                    search_alpha,
                    search_beta,
                    new_bitboard_state,
                )

                if reduce:
                    # Reduced searches express mate distance relative to their
                    # shorter horizon. Restore the requested-depth convention.
                    if score >= 999_999:
                        score += 1
                    elif score <= -999_999:
                        score -= 1

                    # Verify improvements, including apparent cutoffs, at full
                    # depth before updating bounds, history, or the parent TT.
                    if (max_turn and score > alpha) or (not max_turn and score < beta):
                        _, score = self.minimax(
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
                        player,
                        opponent,
                        not max_turn,
                        curr_depth + 1,
                        max_depth,
                        alpha,
                        beta,
                        new_bitboard_state,
                    )

            if time.perf_counter() >= self.deadline:
                raise TimeoutError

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
                # reward cutoffs for either side, keeping scores bounded
                key = (move.src, move.dest, move.size)
                history[key] = min(history.get(key, 0) + depth_left * depth_left, 16_384)

                if curr_depth not in self.killer_moves:
                    self.killer_moves[curr_depth] = []
                killers = self.killer_moves[curr_depth]

                # add killer move or move to front if already exists
                if move in killers:
                    killers.remove(move)
                killers.insert(0, move)

                del killers[4:]  # trim list to cap at 4 kiler moves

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

        if time.perf_counter() >= self.deadline:
            raise TimeoutError

        entry = TTEntry(best_move, depth_left, best_score, flag)
        self.store_tt_entry(tt_key, entry)

        return best_move, best_score

    def count_lines(
        self,
        state: BitBoardState,
        my_small: int,
        my_medium: int,
        my_large: int,
        opp_small: int,
        opp_medium: int,
        opp_large: int,
        my_vulnerable_top_view: int,
        opp_vulnerable_top_view: int,
    ) -> tuple[int, int, int, int, int, int]:
        """
        Count both players' lines and returns diff between "me" and "opponent".

        Large enemy pieces block line features, but never the control count.

        Vulnerable masks contain visible pieces coverable by enemy reserves or visible pieces.

        Three piece lines require a suitable reserve piece or a visible source elsewhere on the
        board. This can lead to rewarding moves that uncover an opponent win, but we will never
        actually take that move as search will filter it out.
        """

        # alias ts so i don't have to type allat
        features = self.bitboard_index

        my_top_view = my_small | my_medium | my_large
        opp_top_view = opp_small | opp_medium | opp_large

        my_feats = features[my_top_view]
        opp_feats = features[opp_top_view]

        # my open lines are lines that are firstly valid, and lines not containing an opp's large goblet
        my_open = self.valid_line_bits & ~features[opp_large].touched
        # same idea for opponent
        opp_open = self.valid_line_bits & ~features[my_large].touched

        my_vulnerable = my_open & features[my_vulnerable_top_view].touched
        opp_vulnerable = opp_open & features[opp_vulnerable_top_view].touched

        my_threes = my_feats.threes & my_open
        opp_threes = opp_feats.threes & opp_open

        # combine line masks for sources that can cover the missing cell
        if my_threes and state.my_large_reserve <= 0:
            large_available = features[my_large].elsewhere
            medium_available = my_open if state.my_medium_reserve else features[my_medium].elsewhere
            small_available = my_open if state.my_small_reserve else features[my_small].elsewhere

            my_threes &= (
                large_available
                | (medium_available & ~features[opp_medium].touched)
                | (small_available & ~features[opp_small | opp_medium].touched)
            )

        if opp_threes and state.opp_large_reserve <= 0:
            large_available = features[opp_large].elsewhere
            medium_available = (
                opp_open if state.opp_medium_reserve else features[opp_medium].elsewhere
            )
            small_available = opp_open if state.opp_small_reserve else features[opp_small].elsewhere

            opp_threes &= (
                large_available
                | (medium_available & ~features[my_medium].touched)
                | (small_available & ~features[my_small | my_medium].touched)
            )

        return (
            (my_feats.ones & my_open).bit_count() - (opp_feats.ones & opp_open).bit_count(),
            (my_feats.twos & my_open).bit_count() - (opp_feats.twos & opp_open).bit_count(),
            my_threes.bit_count() - opp_threes.bit_count(),
            (my_feats.twos & my_vulnerable).bit_count()
            - (opp_feats.twos & opp_vulnerable).bit_count(),
            (my_threes & my_vulnerable).bit_count() - (opp_threes & opp_vulnerable).bit_count(),
            (my_feats.control & self.valid_control_bits).bit_count()
            - (opp_feats.control & self.valid_control_bits).bit_count(),
        )

    def eval(self, state: BitBoardState) -> float:
        self.eval_cnt += 1

        if not self.board_scanned:
            self.scan_board(state)
            self.board_scanned = True

        my_small, my_medium, my_large, opp_small, opp_medium, opp_large = state.visible_layers()

        # larger enemy pieces can cover from reserve or move from the board.
        my_vulnerable = 0
        if state.opp_large_reserve > 0 or opp_large:
            my_vulnerable = my_small | my_medium
        elif state.opp_medium_reserve > 0 or opp_medium:
            my_vulnerable = my_small

        opp_vulnerable = 0
        if state.my_large_reserve > 0 or my_large:
            opp_vulnerable = opp_small | opp_medium
        elif state.my_medium_reserve > 0 or my_medium:
            opp_vulnerable = opp_small

        ones, twos, threes, vulnerable_twos, vulnerable_threes, control = self.count_lines(
            state,
            my_small,
            my_medium,
            my_large,
            opp_small,
            opp_medium,
            opp_large,
            my_vulnerable,
            opp_vulnerable,
        )

        weights = self.eval_weights
        return (
            threes * weights[0]
            + twos * weights[1]
            + ones * weights[2]
            + control * weights[3]
            + (state.my_large_reserve - state.opp_large_reserve) * weights[4]
            + (state.my_medium_reserve - state.opp_medium_reserve) * weights[5]
            + (state.my_small_reserve - state.opp_small_reserve) * weights[6]
            + vulnerable_threes * weights[7]
            + vulnerable_twos * weights[8]
        )
