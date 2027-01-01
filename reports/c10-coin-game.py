"""The coin game of "They Had a Coin Rigged for Them. More Than 1 in 4 Went Broke." (Ground Truth, episode C10)

Every number of ours in the film and on its report page comes from this file.
You need Python 3 and numpy. Run it:  python c10-coin-game.py      (some seconds)

The rules are those of the paper: Victor Haghani and Richard Dewey, "Rational Decision-Making Under Uncertainty:
Observed Betting Patterns on a Biased Coin", draft of October 19, 2016, https://arxiv.org/abs/1701.01427
  $25 to start, heads 60 of 100, bets in whole cents, about 300 flips in half an hour, top prize $250.
  "Went broke" = under $2 at the end. "Reached the top" on this page = the pile is at $250; the player stops there.
We do not have the program of the paper. This is our own.
"""
import datetime as dt
from fractions import Fraction as Q
from itertools import combinations
from math import comb
import numpy as np

ORDER = "HTHHTHTHHT"                                  # the ten flips of our example: six heads, four tails
ALL = ["".join("H" if i in h else "T" for i in range(10)) for h in combinations(range(10), 6)]      # all 210 orders
PLAYERS = {"everything": Q(1), "half": Q(1, 2), "a fifth": Q(1, 5)}
SEED, GAMES, FLIPS = 20261229, 20_000, 300

def walk(share, order=ORDER, cents=False):
    """the pile after each flip; a win pays what was bet; cents = every bet is rounded down to whole cents"""
    pile = Q(25); row = [pile]
    for flip in order:
        bet = pile * share
        if cents: bet = Q(int(bet * 100), 100)
        pile = pile + bet if flip == "H" else pile - bet
        row.append(pile)
    return row

def number(n):
    """the viewer's number: n of 25 dollars, the same share kept. End after our ten flips, lowest and highest end over all orders (bets in whole cents)"""
    s = Q(n, 25); ends = [walk(s, o, True)[-1] for o in ALL]
    return round(float(walk(s)[-1]), 2), float(min(ends)), float(max(ends))

def chances(num, den, flips=FLIPS, fixed=0, p=.6):
    """exact chances of a whole game, by adding up every possible pile, no random numbers. The share num/den is kept; fixed = always this many cents"""
    cap = 25000; m = np.arange(cap)
    bet = np.minimum(m, fixed) if fixed else np.where(m > 0, np.minimum(np.maximum(1, m * num // den), m), 0)
    up, down = np.minimum(m + bet, cap), m - bet
    v = np.zeros(cap + 1); v[2500] = 1; top = 0.0
    for _ in range(flips):
        w = np.bincount(up, v[:cap] * p, cap + 1) + np.bincount(down, v[:cap] * (1 - p), cap + 1)
        top += w[cap]; w[cap] = 0; v = w
    return round(100 * top, 2), round(100 * float(v[:200].sum()), 2)       # of 100 games: at $250, under $2 at the end

def games(share=0., fixed=None, p=.6):
    """20,000 games with random numbers. Of 100 games: at $250, under $2 at the end; and the middle one of all ends in dollars (about half end above it, about half below)"""
    r = np.random.default_rng(SEED); m = np.full(GAMES, 2500, np.int64)
    for _ in range(FLIPS):
        on = (m > 0) & (m < 25000)
        bet = np.minimum(m, fixed) if fixed else np.maximum(1, np.floor(m * share + 1e-9).astype(np.int64))
        bet = np.where(on, np.minimum(bet, m), 0)
        m = np.minimum(np.where(r.random(GAMES) < p, m + bet, m - bet), 25000)
    return round(100 * float((m >= 25000).mean()), 2), round(100 * float((m < 200).mean()), 2), float(np.median(m)) / 100

def results():
    R = {"players": {k: [round(float(x), 2) for x in walk(s)] for k, s in PLAYERS.items()}}
    R["players_whole_cents"] = {k: float(walk(s, cents=True)[-1]) for k, s in PLAYERS.items()}
    R["players_all_orders"] = {k: [float(f(walk(s, o, True)[-1] for o in ALL)) for f in (min, max)] for k, s in PLAYERS.items()}
    R["orders"] = len(ALL)
    R["exactly_six_heads"] = round(100 * comb(10, 6) * .6 ** 6 * .4 ** 4, 2)
    R["numbers"] = {n: number(n) for n in range(1, 26)}
    a, b, c = dt.date(1997, 10, 14), dt.date(1998, 8, 21), dt.date(1998, 9, 23)
    R["calendar"] = {"21 August 1998": b.strftime("%A"), "days to 23 September 1998": (c - b).days, "days since 14 October 1997": (b - a).days}
    R["people"] = {"28% of 61": [k for k in range(62) if round(100 * k / 61) == 28], "21% of 61": [k for k in range(62) if round(100 * k / 61) == 21], "7,253 flips / 31 people": round(7253 / 31, 2)}
    S = {"4%": (1, 25), "8%": (2, 25), "10%": (1, 10), "15%": (3, 20), "20%": (1, 5), "40%": (2, 5), "50%": (1, 2)}
    R["chances_300"] = {k: chances(*s) for k, s in S.items()}; R["chances_300"]["$1 every time"] = chances(0, 1, fixed=100)
    R["chances_234"] = {k: chances(*S[k], flips=234) for k in ("10%", "15%", "20%")}
    R["games_20000"] = {k: games(x) for k, x in (("10%", .10), ("15%", .15), ("20%", .20))}; R["games_20000"]["$1 every time"] = games(fixed=100)
    R["control_fair_coin_20%"] = games(.20, p=.5); R["control_always_heads_20%"] = games(.20, p=1.)
    return R

if __name__ == "__main__":
    R = results()
    print("1. Three players, the same ten flips:", " ".join(ORDER))
    for k, row in R["players"].items(): print("   %-10s" % k, " ".join("%6.2f" % x for x in row), "  | bets in whole cents:", "%.2f" % R["players_whole_cents"][k], " all", R["orders"], "orders:", *R["players_all_orders"][k])
    print("2. Your number, kept as a share of the pile, after those same ten flips (all orders: lowest, highest)")
    for n, (e, lo, hi) in R["numbers"].items(): print("   $%-2d -> $%5.2f   (%5.2f to %5.2f)" % (n, e, lo, hi))
    print("   Exactly six heads in ten flips: in %.2f of 100 tries" % R["exactly_six_heads"])
    print("3. Calendar and people:", R["calendar"], R["people"])
    print("4. Exact chances, of 100 games: top prize, broke")
    for k, v in R["chances_300"].items(): print("   300 flips, %-14s %6.2f %6.2f" % (k, *v))
    for k, v in R["chances_234"].items(): print("   234 flips, %-14s %6.2f %6.2f" % (k, *v))
    print("5. The same with 20,000 random games of 300 flips: top prize, broke, middle end in dollars")
    for k, v in R["games_20000"].items(): print("   %-14s %6.2f %6.2f %7.2f" % (k, *v))
    print("   Controls with a fifth of the pile: fair coin", R["control_fair_coin_20%"], " always heads", R["control_always_heads_20%"])
