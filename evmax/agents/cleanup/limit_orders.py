"""Limit orders the user logged from the dashboard order ticket (record-only).

evmax never talks to an exchange order API. When the user rests a limit order
on Kalshi or Polymarket US by hand, the order ticket logs it here so the
dashboard's Portfolio → Resting orders tab can list exactly the orders the user
has open, count down to kickoff, and offer one-click Filled / Cancel.

State machine on ``ev_predictions.order_status``::

    NULL ──log──▶ resting ──fill (record_maker_fill)──▶ filled
                     │                                     │
                     └──cancel──▶ cancelled      unplace ──┘ (back to resting)

A row can be logged again after a cancel (the user re-rests it). The helpers
never commit — the caller owns the transaction, like
:mod:`evmax.agents.cleanup.maker_fill`.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

from evmax.agents.cleanup.maker_fill import MakerFillError, normalize_fill_price

ORDER_RESTING = "resting"
ORDER_FILLED = "filled"
ORDER_CANCELLED = "cancelled"


class LimitOrderError(MakerFillError):
    """A limit order that cannot be logged or cancelled (``reason`` slug + message)."""


def log_limit_order(
    conn: sqlite3.Connection,
    market_id: str,
    price: Any,
    stake: Any,
    *,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Mark one prediction row as having a resting limit order at ``price``.

    ``price`` accepts cents or a fraction (same rule as maker fills). Raises
    :class:`LimitOrderError` with reason ``missing_market_id``,
    ``invalid_price``, ``invalid_stake``, ``not_found``, ``already_placed``,
    ``voided``, ``resolved`` or ``already_resting``.
    """
    if not market_id:
        raise LimitOrderError("missing_market_id", "Missing market_id.")
    try:
        prob = normalize_fill_price(price)
    except MakerFillError as err:
        raise LimitOrderError(err.reason, str(err)) from None
    try:
        stake_amt = float(stake)
    except (TypeError, ValueError):
        raise LimitOrderError("invalid_stake", f"Invalid stake: {stake!r} - must be > 0.") from None
    if not stake_amt > 0:
        raise LimitOrderError("invalid_stake", f"Invalid stake: {stake!r} - must be > 0.")

    row = conn.execute(
        """SELECT p.placed, p.voided, p.order_status, o.outcome
           FROM ev_predictions p
           LEFT JOIN ev_outcomes o ON o.market_id = p.market_id
           WHERE p.market_id = ?""",
        (market_id,),
    ).fetchone()
    if row is None:
        raise LimitOrderError("not_found", f"No prediction row for {market_id!r} (try rescanning).")
    if row["placed"]:
        raise LimitOrderError("already_placed", f"{market_id} is already a position.")
    if row["voided"]:
        raise LimitOrderError("voided", f"{market_id} is voided.")
    if row["outcome"] is not None:
        raise LimitOrderError("resolved", f"{market_id} has already settled.")
    if row["order_status"] == ORDER_RESTING:
        raise LimitOrderError("already_resting", f"{market_id} already has a resting order.")

    now_str = (now or datetime.now(timezone.utc)).isoformat()
    conn.execute(
        """UPDATE ev_predictions
           SET order_status = ?, order_price = ?, order_stake = ?, order_at = ?
           WHERE market_id = ?""",
        (ORDER_RESTING, prob, stake_amt, now_str, market_id),
    )
    return {"market_id": market_id, "order_price": round(prob, 4), "order_stake": round(stake_amt, 2)}


def _has_order_columns(conn: sqlite3.Connection) -> bool:
    # get_connection() always migrates the column in; hand-built test schemas
    # and old read-only copies may not have it, and must keep working.
    return any(r[1] == "order_status" for r in conn.execute("PRAGMA table_info(ev_predictions)"))


def mark_order_filled(conn: sqlite3.Connection, market_id: str) -> None:
    """resting → filled. Called when a maker fill is recorded for the row."""
    if _has_order_columns(conn):
        conn.execute(
            "UPDATE ev_predictions SET order_status = ? WHERE market_id = ? AND order_status = ?",
            (ORDER_FILLED, market_id, ORDER_RESTING),
        )


def restore_order_resting(conn: sqlite3.Connection, market_id: str) -> None:
    """filled → resting. Called when a placed row is un-placed (undo of Filled)."""
    if _has_order_columns(conn):
        conn.execute(
            "UPDATE ev_predictions SET order_status = ? WHERE market_id = ? AND order_status = ?",
            (ORDER_RESTING, market_id, ORDER_FILLED),
        )


def cancel_limit_order(conn: sqlite3.Connection, market_id: str) -> None:
    """Mark a resting order cancelled. Raises ``LimitOrderError('not_resting')``."""
    cur = conn.execute(
        "UPDATE ev_predictions SET order_status = ? WHERE market_id = ? AND order_status = ?",
        (ORDER_CANCELLED, market_id, ORDER_RESTING),
    )
    if cur.rowcount == 0:
        raise LimitOrderError("not_resting", f"{market_id} has no resting order.")
