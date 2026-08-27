"""Tests for cost modeling (commission, slippage, short borrow)."""
from __future__ import annotations

import pytest

from backtester.costs import CostConfig, apply_costs, accrue_borrow


def test_zero_costs_default() -> None:
    cfg = CostConfig()
    fp, comm = apply_costs(100, "buy", 50.0, cfg)
    assert fp == 50.0
    assert comm == 0.0


def test_slippage_adds_to_buy_fill() -> None:
    cfg = CostConfig(slippage_pct=0.001)
    fp, _ = apply_costs(100, "buy", 100.0, cfg)
    assert fp == pytest.approx(100.1)


def test_slippage_subtracts_from_sell_fill() -> None:
    cfg = CostConfig(slippage_pct=0.001)
    fp, _ = apply_costs(100, "sell", 100.0, cfg)
    assert fp == pytest.approx(99.9)


def test_commission_per_share() -> None:
    cfg = CostConfig(commission_per_share=0.005)
    _, comm = apply_costs(1000, "buy", 50.0, cfg)
    assert comm == pytest.approx(5.0)


def test_min_commission_applies() -> None:
    cfg = CostConfig(commission_per_share=0.005, min_commission_per_order=10.0)
    _, comm = apply_costs(10, "buy", 50.0, cfg)  # 0.05 by per-share
    assert comm == pytest.approx(10.0)


def test_no_min_when_per_share_exceeds_min() -> None:
    cfg = CostConfig(commission_per_share=0.01, min_commission_per_order=1.0)
    _, comm = apply_costs(1000, "buy", 50.0, cfg)  # 10.0 > 1.0
    assert comm == pytest.approx(10.0)


def test_borrow_accrual_daily() -> None:
    cfg = CostConfig(borrow_rate_annual=0.03)
    cost = accrue_borrow(100, 50.0, cfg)  # notional = 5000
    expected = 5000 * (0.03 / 252)
    assert cost == pytest.approx(expected)


def test_borrow_zero_when_no_short() -> None:
    cfg = CostConfig(borrow_rate_annual=0.03)
    assert accrue_borrow(0, 50.0, cfg) == 0.0
    assert accrue_borrow(-50, 50.0, cfg) == 0.0  # long position, not short