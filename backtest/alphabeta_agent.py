"""Alpha-beta baseline: a fixed-depth alpha-beta search with a simple line-counting evaluation.

This is the "simple alpha-beta baseline with heuristic evaluation" of the project description.
Its strength depends only on MAX_DEPTH, not on the speed of your computer, so it plays the same
on your laptop as on the tournament machine.

Play against it:
    python simulator.py --player_1 student_agent --player_2 agents/alphabeta_agent.py --autoplay --strict

Seed: by default every game uses a fresh random seed (ties between equally good moves are broken
at random). Set the environment variable BASELINE_SEED to an integer to replay the same games.
"""
from __future__ import annotations

import os
import random
import time

from agents.agent import Agent
from helpers import Move, LINES
from store import register_agent
import constants

MAX_DEPTH = 2
TIME_CAP = 1.5
FULL = 0xFFFF


def from_arrays(board, reserves):
    """Convert the referee's numpy arrays to (bb, res, obstacle_mask)."""
    bb, obs = [0] * 6, 0
    for r in range(4):
        for c in range(4):
            bit = 1 << (r * 4 + c)
            for s in range(3):
                v = board[r, c, s]
                if v == 1:
                    bb[s] |= bit
                elif v == 2:
                    bb[3 + s] |= bit
                elif v == 3:
                    obs |= bit
    res = [int(reserves[1, s]) for s in range(3)] + [int(reserves[2, s]) for s in range(3)]
    return bb, res, obs


def line_masks(win_length, obs):
    """Bit masks of the winning lines; lines through the obstacle can never be completed, so they are left out."""
    masks = []
    for line in LINES[win_length]:
        m = sum(1 << (r * 4 + c) for r, c in line)
        if not m & obs:
            masks.append(m)
    return masks


def tops(bb):
    """Return (top1, top2): the cells whose top piece belongs to player 1 / player 2."""
    s1, m1, l1, s2, m2, l2 = bb
    any_l = l1 | l2
    any_ml = m1 | m2 | any_l
    return l1 | (m1 & ~any_l) | (s1 & ~any_ml), l2 | (m2 & ~any_l) | (s2 & ~any_ml)


def winner_after(bb, mover, lines):
    """The winner right after `mover` moved (0 if none). The opponent's line is checked first."""
    top1, top2 = tops(bb)
    mine, theirs = (top1, top2) if mover == 1 else (top2, top1)
    for m in lines:
        if theirs & m == m:
            return 3 - mover
    for m in lines:
        if mine & m == m:
            return mover
    return 0


def gen_moves(bb, res, obs, player, allow_moves):
    """Every legal move of `player`, as (src, dest, size) tuples."""
    s1, m1, l1, s2, m2, l2 = bb
    any_l = l1 | l2
    any_ml = m1 | m2 | any_l
    free = FULL & ~obs
    dest = (free & ~(s1 | s2 | any_ml), free & ~any_ml, free & ~any_l)
    k = 0 if player == 1 else 3
    moves = []
    for s in (0, 1, 2):
        if res[k + s]:
            d = dest[s]
            while d:
                low = d & -d
                moves.append((-1, low.bit_length() - 1, s))
                d ^= low
    if allow_moves:
        own_top = (bb[k] & ~any_ml, bb[k + 1] & ~any_l, bb[k + 2])
        for s in (0, 1, 2):
            src = own_top[s]
            while src:
                sb = src & -src
                src ^= sb
                si = sb.bit_length() - 1
                d = dest[s] & ~sb
                while d:
                    low = d & -d
                    moves.append((si, low.bit_length() - 1, s))
                    d ^= low
    return moves


def apply(bb, res, player, mv):
    """Play move `mv` for `player`, changing bb and res in place."""
    src, dst, s = mv
    k = (0 if player == 1 else 3) + s
    if src < 0:
        res[k] -= 1
    else:
        bb[k] &= ~(1 << src)
    bb[k] |= 1 << dst


def undo(bb, res, player, mv):
    """Take back move `mv` of `player` (the exact reverse of apply)."""
    src, dst, s = mv
    k = (0 if player == 1 else 3) + s
    bb[k] &= ~(1 << dst)
    if src < 0:
        res[k] += 1
    else:
        bb[k] |= 1 << src


def to_move(mv):
    """Convert (src, dest, size) to the referee's helpers.Move."""
    src, dst, s = mv
    return Move(None if src < 0 else divmod(src, 4), divmod(dst, 4), s)


WIN = 1_000_000
LINE_WEIGHTS = {3: (0, 1, 10, 0), 4: (0, 1, 5, 25, 0)}


def evaluate(bb, player, lines, weights):
    """Score the position for `player`: open lines of `player` count plus, the opponent's count minus.

    A line is open for a player if no opponent piece is on top in any of its cells. More pieces
    in an open line are worth much more (weights grow quickly).
    """
    top1, top2 = tops(bb)
    mine, theirs = (top1, top2) if player == 1 else (top2, top1)
    score = 0
    for m in lines:
        a, b = mine & m, theirs & m
        if a:
            if not b:
                score += weights[a.bit_count()]
        elif b:
            score -= weights[b.bit_count()]
    return score


class _OutOfTime(Exception):
    pass


@register_agent("student_agent")
class AlphaBetaAgent(Agent):
    """Searches MAX_DEPTH plies with alpha-beta pruning and scores the leaves with evaluate()."""

    def __init__(self, seed=None, max_depth=MAX_DEPTH):
        super().__init__()
        self.name = "AlphaBetaBaseline"
        if seed is None:
            seed = os.environ.get("BASELINE_SEED")
        self.rng = random.Random(None if seed is None else int(seed))
        self.max_depth = max_depth
        self.calls = 0

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.deadline = start + TIME_CAP
        self.allow_moves = constants.ALLOW_MOVES
        bb, res, self.obs = from_arrays(board, reserves)
        self.lines = line_masks(constants.WIN_LENGTH, self.obs)
        self.weights = LINE_WEIGHTS[constants.WIN_LENGTH]
        self.ply = 2 * self.calls + player - 1 if self.allow_moves else 0
        self.calls += 1
        self.nodes = 0

        moves = gen_moves(bb, res, self.obs, player, self.allow_moves)
        self.rng.shuffle(moves)
        best = moves[0]
        for depth in range(1, self.max_depth + 1):
            try:
                value, best = self.search_root(bb, res, player, depth, moves)
            except _OutOfTime:
                break
            moves.remove(best)
            moves.insert(0, best)
            if abs(value) >= WIN - 1000:
                break
        return to_move(best)

    def search_root(self, bb, res, player, depth, moves):
        best_value, best_move = -2 * WIN, moves[0]
        alpha = -2 * WIN
        for mv in moves:
            value = self.value_after(bb, res, player, mv, depth, alpha, 2 * WIN, self.ply, 0)
            if value > best_value:
                best_value, best_move = value, mv
            alpha = max(alpha, value)
        return best_value, best_move

    def value_after(self, bb, res, player, mv, depth, alpha, beta, ply, dist):
        """Value for `player` of playing `mv` now, searched `depth` plies deep (including mv)."""
        apply(bb, res, player, mv)
        w = winner_after(bb, player, self.lines)
        if w == player:
            value = WIN - dist
        elif w:
            value = -(WIN - dist)
        elif ply + 1 >= constants.MAX_PLIES:
            value = 0
        else:
            value = -self.negamax(bb, res, 3 - player, depth - 1, -beta, -alpha, ply + 1, dist + 1)
        undo(bb, res, player, mv)
        return value

    def negamax(self, bb, res, player, depth, alpha, beta, ply, dist):
        """Value of the position for `player`, who is to move."""
        self.nodes += 1
        if self.nodes & 1023 == 0 and time.perf_counter() > self.deadline:
            raise _OutOfTime
        if depth == 0:
            return evaluate(bb, player, self.lines, self.weights)
        moves = gen_moves(bb, res, self.obs, player, self.allow_moves)
        if not moves:
            if self.allow_moves:
                return -(WIN - dist)
            if not gen_moves(bb, res, self.obs, 3 - player, False):
                return 0
            return -self.negamax(bb, res, 3 - player, depth - 1, -beta, -alpha, ply + 1, dist + 1)
        best = -2 * WIN
        for mv in moves:
            value = self.value_after(bb, res, player, mv, depth, alpha, beta, ply, dist)
            if value > best:
                best = value
                if value > alpha:
                    alpha = value
                    if alpha >= beta:
                        break
        return best
