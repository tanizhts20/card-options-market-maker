import random
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np

HIDDEN_CARDS = 8
ASSETS = ("red", "black", "basket")
SUITS = {"♥": "red", "♦": "red", "♠": "black", "♣": "black"}
STRIKE = 56
TRADES_PER_ROUND = 5
INFORMED_SHARE = 0.25
PEEK = 2
GAMMA = 0.01
LEARN = 0.04
HEDGE_COST = 0.5
GAMES = 2000


def make_deck():
    return [(value, suit) for suit in SUITS for value in range(1, 14)]


def payoff(card, asset):
    value, suit = card
    return value if asset in ("basket", SUITS[suit]) else 0


def price(revealed, unseen, asset):
    known = sum(payoff(card, asset) for card in revealed)
    remaining = HIDDEN_CARDS - len(revealed)
    values = [payoff(card, asset) for card in unseen]
    size = len(values)
    mean = sum(values) / size
    variance = sum((v - mean) ** 2 for v in values) / size
    total_variance = remaining * variance * (size - remaining) / (size - 1)
    return known + remaining * mean, total_variance ** 0.5


@lru_cache(maxsize=None)
def sum_distribution(values, draws):
    top = 13 * draws
    ways = np.zeros((draws + 1, top + 1))
    ways[0, 0] = 1
    for v in values:
        for k in range(draws, 0, -1):
            ways[k, v:] += ways[k - 1, :top + 1 - v]
    return ways[draws] / ways[draws].sum()


def option_price(revealed, unseen):
    known = sum(value for value, _ in revealed)
    values = tuple(sorted(value for value, _ in unseen))
    probs = sum_distribution(values, HIDDEN_CARDS - len(revealed))
    payouts = np.maximum(known + np.arange(len(probs)) - STRIKE, 0)
    fair = probs @ payouts
    sd = np.sqrt(probs @ (payouts - fair) ** 2)
    delta = probs[payouts > 0].sum()
    return float(fair), float(sd), float(delta)


def make_quotes(fair, sd, inventory, gamma, signal):
    centre = fair + signal - gamma * inventory * sd ** 2
    half_spread = 0.5 + 0.25 * sd
    return max(centre - half_spread, 0), max(centre + half_spread, 0.1)


def bot_order(rng, bid, ask, fair, sd, insight):
    if rng.random() < INFORMED_SHARE:
        estimate = insight
    else:
        estimate = rng.gauss(fair, sd + 1)
    if estimate > ask:
        return 1
    if estimate < bid:
        return -1
    return 0


def play_game(seed, gamma=0.0, learn=0.0, hedge=False):
    rng = random.Random(seed)
    deck = make_deck()
    rng.shuffle(deck)
    products = ASSETS + ("call",)
    inventory = dict.fromkeys(products, 0)
    signal = dict.fromkeys(products, 0.0)
    cash, hedge_units, hedge_cash = 0.0, 0, 0.0
    history = {"pnl": [], "call": [], "delta": [], "hedge": []}
    quotes = {p: {"fair": [], "bid": [], "ask": [], "inventory": []} for p in products}
    history["quotes"] = quotes

    for count in range(HIDDEN_CARDS):
        revealed, unseen = deck[:count], deck[count:]
        peeked = min(count + PEEK, HIDDEN_CARDS)
        market = {a: price(revealed, unseen, a) for a in ASSETS}
        insight = {a: price(deck[:peeked], deck[peeked:], a)[0] for a in ASSETS}
        call_fair, call_sd, delta = option_price(revealed, unseen)
        market["call"] = (call_fair, call_sd)
        insight["call"] = option_price(deck[:peeked], deck[peeked:])[0]
        signal = dict.fromkeys(products, 0.0)

        for _ in range(TRADES_PER_ROUND):
            for p in products:
                fair, sd = market[p]
                bid, ask = make_quotes(fair, sd, inventory[p], gamma, signal[p])
                side = bot_order(rng, bid, ask, fair, sd, insight[p])
                if side:
                    inventory[p] -= side
                    cash += ask if side == 1 else -bid
                    signal[p] += side * learn * sd

        if hedge:
            target = -round(inventory["call"] * delta)
            change = target - hedge_units
            hedge_cash -= change * market["basket"][0] + abs(change) * HEDGE_COST
            hedge_units = target

        for p in products:
            fair, sd = market[p]
            bid, ask = make_quotes(fair, sd, inventory[p], gamma, signal[p])
            for key, item in zip(("fair", "bid", "ask", "inventory"),
                                 (fair, bid, ask, inventory[p])):
                quotes[p][key].append(item)

        value = cash + hedge_cash + hedge_units * market["basket"][0]
        value += sum(inventory[p] * market[p][0] for p in products)
        history["pnl"].append(value)
        history["call"].append(call_fair)
        history["delta"].append(delta)
        history["hedge"].append(hedge_units)

    totals = {a: sum(payoff(c, a) for c in deck[:HIDDEN_CARDS]) for a in ASSETS}
    totals["call"] = max(totals["basket"] - STRIKE, 0)
    final = cash + hedge_cash + hedge_units * totals["basket"]
    final += sum(inventory[p] * totals[p] for p in products)
    history["pnl"].append(final)
    return final, history


def plot_quotes(quotes):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    rounds = range(1, HIDDEN_CARDS + 1)
    for column, (name, data) in enumerate(quotes.items()):
        top, bottom = axes[0, column], axes[1, column]
        top.plot(rounds, data["fair"], marker="o", label="fair")
        top.fill_between(rounds, data["bid"], data["ask"], alpha=0.25, label="bid-ask")
        top.set_title(f"{name.title()} quotes")
        top.legend()
        bottom.bar(rounds, data["inventory"])
        bottom.axhline(0, color="black", linewidth=0.8)
        bottom.set_title(f"{name.title()} inventory")
        bottom.set_xlabel("round")
    fig.tight_layout()
    fig.savefig("quotes_v2.png", dpi=150)


def main():
    strategies = {
        "naive": {},
        "skew": {"gamma": GAMMA},
        "skew + learning": {"gamma": GAMMA, "learn": LEARN},
        "skew + learning + hedge": {"gamma": GAMMA, "learn": LEARN, "hedge": True},
    }
    results = {name: np.array([play_game(s, **kw)[0] for s in range(GAMES)])
               for name, kw in strategies.items()}

    print(f"{'strategy':<26}{'mean':>8}{'sd':>8}{'mean/sd':>9}{'losses':>8}")
    for name, r in results.items():
        print(f"{name:<26}{r.mean():>8.1f}{r.std():>8.1f}"
              f"{r.mean() / r.std():>9.2f}{np.mean(r < 0):>8.1%}")

    seed = random.randrange(GAMES)
    _, history = play_game(seed, GAMMA, LEARN, True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].boxplot(list(results.values()), showfliers=False)
    axes[0, 0].set_xticks(range(1, 5), ["naive", "skew", "+learn", "+hedge"])
    axes[0, 0].set_title(f"Final profit over {GAMES} games")
    axes[0, 1].plot(history["pnl"], marker="o")
    axes[0, 1].set_title("Profit in one game (full strategy)")
    axes[1, 0].plot(range(1, 9), history["call"], marker="o", label="call value")
    axes[1, 0].plot(range(1, 9), [10 * d for d in history["delta"]],
                    marker="s", label="delta x 10")
    axes[1, 0].set_title("Call option")
    axes[1, 0].legend()
    axes[1, 1].step(range(1, 9), history["hedge"], where="mid")
    axes[1, 1].set_title("Basket units held as hedge")
    fig.tight_layout()
    fig.savefig("results_v2.png", dpi=150)
    plot_quotes(history["quotes"])
    plt.show()


if __name__ == "__main__":
    main()
