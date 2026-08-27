"""Cost modeling: commission, slippage, short borrow."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class CostConfig:
    commission_per_share: float = 0.0
    min_commission_per_order: float = 0.0
    slippage_pct: float = 0.0
    borrow_rate_annual: float = 0.0


def apply_costs(
    target_shares: int,
    side: Side,
    open_price: float,
    cost_config: CostConfig,
) -> tuple[float, float]:
    """Compute fill price + commission for a market order at open."""
    if target_shares == 0:
        return open_price, 0.0
    sign = 1 if side == "buy" else -1
    fill_price = open_price * (1.0 + sign * cost_config.slippage_pct)
    commission = max(
        abs(target_shares) * cost_config.commission_per_share,
        cost_config.min_commission_per_order,
    )
    return fill_price, commission


def accrue_borrow(
    shares_held_short: int, close_price: float, cost_config: CostConfig
) -> float:
    """Daily borrow cost for a short position; returns dollars to subtract from cash."""
    if shares_held_short <= 0:
        return 0.0
    notional = shares_held_short * close_price
    return notional * (cost_config.borrow_rate_annual / 252)