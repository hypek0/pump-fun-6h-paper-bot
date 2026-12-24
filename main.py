# Momentum entries use paced probes, small adds, and risk-based exits.
"""Deterministic paper-trading strategy for the pumpfun-replay/v2 harness."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot

WINDOW = 45
MIN_AGE = 250
MIN_NET_SOL = 2.0
MIN_BUYS = 9
MIN_BUYERS = 9
MIN_UP = 0.08
MAX_UP = 0.8
MIN_RQ_SOL = 6.0
MAX_RQ_SOL = 60.0
STAKE_SOL = 0.10
INITIAL_SOL = 0.10
ADD_SOL = 0.01
STOP = 0.05
TRAIL = 0.30
TRAIL_ARM = 0.13
TP = 0.5
MAX_HOLD = 600
COOLDOWN = 600
MAX_ENTRIES_PER_COIN = 1
BUY_SLIPPAGE_BPS = 2000
SELL_SLIPPAGE_BPS = 10000
LAMPORTS = 1_000_000_000
FEE_FACTOR = 0.9875

# The harness calls the strategy repeatedly in one process. Module-level data is
# intentionally limited to replay-derived state, so identical streams give the
# same orders.
tapes = {}
create_slots = {}
held = {}
entries_per_mint = {}
last_exit = {}
sell_in_flight = set()
entered_coins = set()
probe_mints = set()
first_slot = None


def _curve_price(curve):
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def _liquidation_value(curve, token_amount):
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return (curve.virtual_quote_reserves * token_amount /
            (curve.virtual_token_reserves + token_amount) * FEE_FACTOR)


def _window(mint, slot):
    cutoff = slot - WINDOW
    return [trade for trade in tapes.get(mint, ()) if trade[0] >= cutoff]


def _flow(trades):
    return sum(amount if is_buy else -amount for _, is_buy, amount, _, _ in trades)


def _buy_order(mint, amount):
    return {"side": "buy", "mint": mint, "quote_lamports": int(amount),
            "max_slippage_bps": BUY_SLIPPAGE_BPS}


def _sell_order(mint, token_amount):
    return {"side": "sell", "mint": mint, "token_amount": int(token_amount),
            "max_slippage_bps": SELL_SLIPPAGE_BPS}


def on_batch(state, batch):
    global first_slot
    orders = []
    if first_slot is None:
        first_slot = state.slot

    # 1. Resolve sell-in-flight flags from fills.
    for fill in batch.get("fills", ()):
        if fill.get("side") == "sell" and fill.get("status") in ("filled", "rejected"):
            sell_in_flight.discard(fill.get("mint"))

    # 2. Fold events and retain mints in first-touch order.
    touched = []
    touched_set = set()
    for event in batch.get("events", ()):
        kind = event.get("event")
        mint = event.get("mint")
        if kind == "CreateEvent":
            create_slots[mint] = event.get("slot", state.slot)
        elif kind == "TradeEvent":
            if mint not in touched_set:
                touched_set.add(mint)
                touched.append(mint)
            curve = state.curves.get(mint)
            # Events carry post-trade virtual reserves; use them for tape price.
            vt = int(event.get("virtual_token_reserves", 0) or 0)
            vq = int(event.get("virtual_quote_reserves", 0) or 0)
            price = vq / vt if vt > 0 else (_curve_price(curve) if curve else 0.0)
            trade_slot = int(event.get("slot", state.slot))
            amount = int(event.get("sol_amount", 0)) / LAMPORTS
            tapes.setdefault(mint, []).append((trade_slot, bool(event.get("is_buy")),
                                                amount, event.get("user", ""), price))
            if len(tapes[mint]) > 600:
                del tapes[mint][:len(tapes[mint]) - 450]
        elif kind == "CompleteEvent":
            # Completion is authoritative on the current curve object; no tape mutation.
            pass

    pending_mints = {pending.order.get("mint") for pending in state.pending.values()}
    caps = state.hello.get("caps", {})
    max_open = int(caps.get("max_open_positions", 5))
    max_orders = int(caps.get("max_orders_per_batch", 16))
    free_cash = state.free_cash_lamports()
    committed = state.committed_position_count()

    # 3. Exit or top up existing holdings.
    for mint in list(state.positions.keys()):
        if mint in pending_mints or mint in sell_in_flight:
            continue
        holding = state.positions[mint]
        if holding.cost_lamports <= 0:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        ratio = _liquidation_value(curve, holding.token_amount) / holding.cost_lamports
        record = held.setdefault(mint, {"entry_slot": state.slot, "peak": ratio})
        record["peak"] = max(record.get("peak", ratio), ratio)
        age = max(0, state.slot - record["entry_slot"])
        probe_expired = mint in probe_mints and age >= 150
        should_sell = (ratio <= 1.0 - STOP or ratio >= 1.0 + TP or
                       (record["peak"] >= 1.0 + TRAIL_ARM and
                        ratio <= record["peak"] * (1.0 - TRAIL)) or
                       age >= MAX_HOLD or probe_expired)
        if should_sell and len(orders) < max_orders:
            orders.append(_sell_order(mint, holding.token_amount))
            sell_in_flight.add(mint)
            last_exit[mint] = state.slot
            held.pop(mint, None)
            continue

        cost_sol = holding.cost_lamports / LAMPORTS
        if cost_sol < STAKE_SOL and age >= 3 and len(orders) < max_orders:
            cap = state.max_buy_lamports(mint)
            amount = min(int(ADD_SOL * LAMPORTS), cap,
                         int((STAKE_SOL - cost_sol) * LAMPORTS))
            flow = _flow(_window(mint, state.slot))
            if (amount >= int(0.01 * LAMPORTS) and flow > 0 and ratio >= 0.97 and
                    free_cash >= amount + state.tx_fee_lamports() and committed <= max_open):
                orders.append(_buy_order(mint, amount))
                free_cash -= amount + state.tx_fee_lamports()

    for mint in list(held):
        if mint not in state.positions and mint not in pending_mints:
            held.pop(mint, None)

    # 4. Rank eligible new entries by flow-weighted momentum.
    def room_for_entry():
        return max_open - state.committed_position_count() - sum(
            1 for order in orders if order["side"] == "buy")

    candidates = []
    for mint in touched:
        if (mint in state.positions or mint in pending_mints or mint in sell_in_flight or
                entries_per_mint.get(mint, 0) >= MAX_ENTRIES_PER_COIN):
            continue
        if state.slot - last_exit.get(mint, -10**12) < COOLDOWN:
            continue
        created = create_slots.get(mint)
        curve = state.curves.get(mint)
        if created is None and curve is not None:
            created = curve.created_slot
        if created is None or state.slot - created < MIN_AGE or curve is None or curve.complete:
            continue
        rq_sol = curve.real_quote_reserves / LAMPORTS
        if not MIN_RQ_SOL <= rq_sol <= MAX_RQ_SOL:
            continue
        window = _window(mint, state.slot)
        buys = [trade for trade in window if trade[1]]
        net = _flow(window)
        if not window or len(buys) < MIN_BUYS or len({trade[3] for trade in buys}) < MIN_BUYERS:
            continue
        if net < MIN_NET_SOL:
            continue
        first_price = window[0][4]
        now_price = _curve_price(curve)
        if first_price <= 0:
            continue
        up = now_price / first_price - 1.0
        if not MIN_UP <= up <= MAX_UP or not window[-1][1]:
            continue
        candidates.append((-(net * (1.0 + min(up, 0.5))), mint, curve))

    candidates.sort(key=lambda item: (item[0], item[1]))
    for _, mint, curve in candidates:
        if room_for_entry() <= 0 or len(orders) >= max_orders:
            break
        cap = state.max_buy_lamports(mint)
        amount = min(int(INITIAL_SOL * LAMPORTS), cap)
        if amount < int(0.02 * LAMPORTS) or free_cash < amount + state.tx_fee_lamports():
            continue
        orders.append(_buy_order(mint, amount))
        free_cash -= amount + state.tx_fee_lamports()
        held[mint] = {"entry_slot": state.slot, "peak": 1.0}
        entries_per_mint[mint] = entries_per_mint.get(mint, 0) + 1
        entered_coins.add(mint)

    # 5. Pace probes when the replay has run long enough.
    elapsed = max(0, state.slot - first_slot)
    want = 0 if elapsed <= 3000 else min(26, int(26 * elapsed / 45000) + 1)
    if room_for_entry() > 0 and len(orders) < max_orders and len(entered_coins) < want:
        probes = []
        for mint in touched:
            if (mint in state.positions or mint in pending_mints or mint in sell_in_flight or
                    entries_per_mint.get(mint, 0) >= MAX_ENTRIES_PER_COIN):
                continue
            created = create_slots.get(mint)
            curve = state.curves.get(mint)
            if created is None and curve is not None:
                created = curve.created_slot
            if (created is None or state.slot - created < MIN_AGE or curve is None or curve.complete):
                continue
            rq_sol = curve.real_quote_reserves / LAMPORTS
            window = _window(mint, state.slot)
            net = _flow(window)
            if 3.0 <= rq_sol <= 80.0 and sum(1 for trade in window if trade[1]) >= 3 and net >= -0.5:
                probes.append((-net, mint, curve))
        probes.sort(key=lambda item: (item[0], item[1]))
        for _, mint, curve in probes:
            if room_for_entry() <= 0 or len(orders) >= max_orders:
                break
            cap = state.max_buy_lamports(mint)
            amount = min(int(0.03 * LAMPORTS), cap)
            if amount < int(0.02 * LAMPORTS) or free_cash < amount + state.tx_fee_lamports():
                continue
            orders.append(_buy_order(mint, amount))
            free_cash -= amount + state.tx_fee_lamports()
            held[mint] = {"entry_slot": state.slot, "peak": 1.0}
            entries_per_mint[mint] = entries_per_mint.get(mint, 0) + 1
            entered_coins.add(mint)
            probe_mints.add(mint)

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
