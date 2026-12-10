"""SharpOdds ORM model and Pydantic schema."""

from __future__ import annotations

import enum
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import DateTime, Enum, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from evmax.db import Base


class SharpBook(str, enum.Enum):
    pinnacle = "pinnacle"
    # Not a book: the sector's own model blend used as the anchor where no
    # sharp line exists (evmax/agents/models/model_anchor.py). Archived under
    # this name, so a query for book = 'pinnacle' never returns it.
    evmax_model = "evmax_model"
    fanduel = "fanduel"
    draftkings = "draftkings"
    betmgm = "betmgm"
    pointsbetus = "pointsbetus"
    betonlineag = "betonlineag"
    bovada = "bovada"
    lowvig = "lowvig"
    betrivers = "betrivers"
    williamhill = "williamhill"   # Caesars
    consensus = "consensus"  # multi-book weighted average


class SharpOddsORM(Base):
    __tablename__ = "sharp_odds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String, index=True)
    book: Mapped[str] = mapped_column(Enum(SharpBook))
    sector: Mapped[str] = mapped_column(String)

    outcome_a_label: Mapped[str] = mapped_column(String, default="")
    outcome_b_label: Mapped[str] = mapped_column(String, default="")
    outcome_a_decimal: Mapped[float] = mapped_column(Float)
    outcome_b_decimal: Mapped[float] = mapped_column(Float)
    outcome_draw_decimal: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    true_prob_a: Mapped[float] = mapped_column(Float)
    true_prob_b: Mapped[float] = mapped_column(Float)
    true_prob_draw: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    margin: Mapped[float] = mapped_column(Float)

    event_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class SharpOdds(BaseModel):
    """Pydantic schema for sharp sportsbook odds."""

    event_id: str
    book: SharpBook
    sector: str

    outcome_a_label: str = ""
    outcome_b_label: str = ""
    outcome_a_decimal: float
    outcome_b_decimal: float
    outcome_draw_decimal: Optional[float] = None

    true_prob_a: float = 0.0
    true_prob_b: float = 0.0
    true_prob_draw: Optional[float] = None
    margin: float = 0.0

    # Spread-specific: line from outcome_a's perspective (e.g. -7.5 means team_a -7.5)
    spread_line: Optional[float] = None
    # True when this record is one rung of the book's ALTERNATE spread/total
    # ladder rather than the main line. Lets a venue alt-spread rung price off
    # the book's own posted price for that same line instead of extrapolating a
    # normal CDF off the main line (the alt-spread-ladder feature). The main line
    # is always is_alternate=False. Carried onto totals too for symmetry.
    is_alternate: bool = False

    # Totals-specific: devigged over/under probabilities and the posted line
    total_line: Optional[float] = None
    true_prob_over: Optional[float] = None
    true_prob_under: Optional[float] = None

    # Player prop fields (reuses true_prob_over/true_prob_under for over/under probs)
    prop_player_name: Optional[str] = None  # normalized player name
    prop_stat_type: Optional[str] = None    # "points", "rebounds", "assists", etc.
    prop_l15_games: int = 0                 # games in the L15 sample (0 = unknown)
    prop_minutes_volatile: bool = False      # True if player had abnormal minutes recently
    prop_minutes_cv: float = 0.0             # minutes coefficient of variation

    # Derived records: True when this record is NOT a line the book posted but
    # evmax's own price for one — a player-prop rung re-lined from Pinnacle's
    # single anchor by evmax/ev/prop_pricing.py (or model-blended / bridged in
    # baseball). The book's real quote it came from is kept in anchor_line /
    # anchor_prob_over (for a bridged baseball rung: the player's total-bases
    # line). The archiver files derived rows under book "<book>_derived" so a
    # backtest never reads model output as a Pinnacle alternate line.
    derived: bool = False
    anchor_line: Optional[float] = None
    anchor_prob_over: Optional[float] = None

    # The book's maximum stake on this market, in dollars (Pinnacle's
    # ``limits[type=maxRiskStake].amount``), when the feed carries one. A high
    # limit means the book stands behind the price; a low limit marks a thin,
    # less reliable anchor. Archived for measurement only (2026-12-09): no
    # pricing, matching or sizing path reads it yet. None = unknown.
    max_stake: Optional[float] = None

    # Multi-book consensus: how many books contributed to this estimate
    book_count: int = 1

    event_date: Optional[datetime] = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def probs_sum_to_one(self) -> "SharpOdds":
        # Moneyline / spread validation
        total = self.true_prob_a + self.true_prob_b + (self.true_prob_draw or 0.0)
        if self.true_prob_a > 0 and abs(total - 1.0) > 0.01:
            raise ValueError(f"True probs must sum to ~1.0, got {total}")
        # Totals validation
        if self.true_prob_over is not None and self.true_prob_under is not None:
            ot = self.true_prob_over + self.true_prob_under
            if abs(ot - 1.0) > 0.01:
                raise ValueError(f"true_prob_over + true_prob_under must sum to ~1.0, got {ot}")
        return self

    def to_orm(self) -> SharpOddsORM:
        return SharpOddsORM(**self.model_dump())
