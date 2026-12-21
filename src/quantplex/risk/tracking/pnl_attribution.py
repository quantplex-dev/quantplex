"""Three-way live / target / simulated P&L attribution.

Each book ``X ∈ {live L, target T, simulated S}`` has its P&L computed
independently in base currency over the period:

``P&L_X = Σ_i [ q_{i,start} × (p_{i,end} − p_{i,start}) + Σ_trades q × (p_{i,end} − p_exec) ] + income − fees``

Local prices, income, and fees translate into the base currency through
caller-supplied FX rates. Start values use the start rate, end values use
the end rate, and a trade uses the execution rate. A missing rate is never
treated as 1:1. Same-currency amounts translate at ``1.0``.

The simulated book ``S`` is the target book executed under stated
simulation assumptions: fill price, costs, and timing. Those assumptions
are caller-supplied labels recorded on the run record. This module
measures a supplied simulated book. It does not generate fills, choose
holdings, or emit orders.

Three telescoping effects:

* ``target_pnl`` (paper P&L) = ``P&L_T``
* ``simulation_friction`` = ``P&L_S − P&L_T``
* ``live_slippage`` (live-versus-simulation slippage and operational
  difference) = ``P&L_L − P&L_S``

By construction ``P&L_T + (P&L_S − P&L_T) + (P&L_L − P&L_S) = P&L_L``.

There is no plug term. Reconciliation compares that sum with live P&L
computed independently from the ledger as ``NAV_end − NAV_start − net_flows``.
Any difference is an explicit ``unexplained`` row with a declared
tolerance and a status flag. The difference is never absorbed into an
effect.

Tables align by identifier. Row position is never used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import pandas as pd

from quantplex.risk.schema.errors import MissingDataError
from quantplex.risk.schema.provenance import RunRecord, hash_table, verify_run_record
from quantplex.risk.schema.tables import (
    ColumnSpec,
    TableSpec,
    Unit,
    check_on_missing,
    copy_frame,
)
from quantplex.risk.tracking._common import (
    align_by_identifier,
    as_of_value,
    attach_output,
    canonical_identifier,
    freeze_copy,
    hash_mapping,
    is_missing,
    require_currency_code,
    require_numeric_cell,
    require_parameters,
    require_positive_number,
    require_tolerance,
    snapshot_label,
    stamp_units,
)
from quantplex.risk.tracking.errors import AlignmentError, CurrencyError, TrackingError

HOLDINGS_SPEC = TableSpec(
    name="tracking_holdings",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("quantity", "float64", True, Unit.SHARES),
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
    ),
    index_unique=True,
    index_timezone=None,
    index_name="identifier",
)
PRICES_SPEC = TableSpec(
    name="tracking_prices",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
        ColumnSpec("price_start", "float64", True, Unit.CURRENCY_AMOUNT),
        ColumnSpec("price_end", "float64", True, Unit.CURRENCY_AMOUNT),
        ColumnSpec("fx_start", "float64", True, Unit.LABEL),
        ColumnSpec("fx_end", "float64", True, Unit.LABEL),
    ),
    index_unique=True,
    index_timezone=None,
    index_name="identifier",
)
TRADES_SPEC = TableSpec(
    name="tracking_trades",
    columns=(
        ColumnSpec("identifier", "string", False, Unit.IDENTIFIER),
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("quantity", "float64", True, Unit.SHARES),
        ColumnSpec("exec_price", "float64", True, Unit.CURRENCY_AMOUNT),
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
        ColumnSpec("fx_exec", "float64", True, Unit.LABEL),
    ),
    index_unique=True,
    index_timezone=None,
    index_name="trade_id",
)
CASHFLOWS_SPEC = TableSpec(
    name="tracking_cashflows",
    columns=(
        ColumnSpec("kind", "string", False, Unit.LABEL),
        ColumnSpec("amount", "float64", True, Unit.CURRENCY_AMOUNT),
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
        ColumnSpec("fx_rate", "float64", True, Unit.LABEL),
    ),
    index_unique=True,
    index_timezone=None,
    index_name="cashflow_id",
)

_BOOK_UNITS = {
    "book": Unit.LABEL.value,
    "pnl": Unit.CURRENCY_AMOUNT.value,
    "base_currency": Unit.CURRENCY_CODE.value,
}
_DETAIL_UNITS = {
    "identifier": Unit.IDENTIFIER.value,
    "currency": Unit.CURRENCY_CODE.value,
    "mark_pnl": Unit.CURRENCY_AMOUNT.value,
    "trade_pnl": Unit.CURRENCY_AMOUNT.value,
    "income": Unit.CURRENCY_AMOUNT.value,
    "fees": Unit.CURRENCY_AMOUNT.value,
    "pnl": Unit.CURRENCY_AMOUNT.value,
}
_EFFECT_UNITS = {
    "effect": Unit.LABEL.value,
    "amount": Unit.CURRENCY_AMOUNT.value,
    "base_currency": Unit.CURRENCY_CODE.value,
    "status": Unit.LABEL.value,
}
_REQUIRED_ASSUMPTIONS = ("fill_price", "costs", "timing")
_CONVENTIONS = "quantplex.risk.tracking.pnl.v1"


@dataclass(frozen=True, eq=False)
class BookPnlReport:
    """Independent base-currency P&L for one book."""

    _book: str
    _pnl: float
    _detail: pd.DataFrame
    _summary: pd.DataFrame
    _run: RunRecord
    _base_currency: str
    _on_missing: Literal["raise", "propagate"]

    @property
    def book(self) -> str:
        """Book label: ``live``, ``target``, or ``simulated``."""
        return self._book

    @property
    def pnl(self) -> float:
        """Independent base-currency P&L."""
        return self._pnl

    @property
    def detail(self) -> pd.DataFrame:
        """Defensive copy of the identifier-level P&L table."""
        return freeze_copy(self._detail)

    @property
    def summary(self) -> pd.DataFrame:
        """Defensive copy of the book summary table, including the run record."""
        return freeze_copy(self._summary)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`summary`."""
        return self._run

    @property
    def base_currency(self) -> str:
        """Base currency of the reported P&L."""
        return self._base_currency

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy used by the measurement."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that the stored summary still matches its run record."""
        return verify_run_record(self._summary, self._run)


@dataclass(frozen=True, eq=False)
class PnlAttributionReport:
    """Three-way P&L attribution with an explicit unexplained row."""

    _target_pnl: float
    _simulation_friction: float
    _live_slippage: float
    _live_pnl: float
    _ledger_pnl: float
    _unexplained: float
    _tolerance: float
    _status: str
    _effects: pd.DataFrame
    _books: pd.DataFrame
    _run: RunRecord
    _base_currency: str
    _on_missing: Literal["raise", "propagate"]

    @property
    def target_pnl(self) -> float:
        """Paper P&L of the target book, ``P&L_T``."""
        return self._target_pnl

    @property
    def simulation_friction(self) -> float:
        """``P&L_S − P&L_T``."""
        return self._simulation_friction

    @property
    def live_slippage(self) -> float:
        """``P&L_L − P&L_S``."""
        return self._live_slippage

    @property
    def live_pnl(self) -> float:
        """Independent live-book P&L, ``P&L_L``."""
        return self._live_pnl

    @property
    def ledger_pnl(self) -> float:
        """Live P&L from the ledger: ``NAV_end − NAV_start − net_flows``."""
        return self._ledger_pnl

    @property
    def unexplained(self) -> float:
        """``ledger_pnl − live_pnl``. Never absorbed into an effect."""
        return self._unexplained

    @property
    def tolerance(self) -> float:
        """Declared absolute base-currency reconciliation tolerance."""
        return self._tolerance

    @property
    def status(self) -> str:
        """``reconciled`` when ``|unexplained|`` is within tolerance, else ``unexplained``."""
        return self._status

    @property
    def effects(self) -> pd.DataFrame:
        """Defensive copy of the effects table, including the run record."""
        return freeze_copy(self._effects)

    @property
    def books(self) -> pd.DataFrame:
        """Defensive copy of the independent book P&L table."""
        return freeze_copy(self._books)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`effects`."""
        return self._run

    @property
    def base_currency(self) -> str:
        """Base currency of the reported amounts."""
        return self._base_currency

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy used by the measurement."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that the stored effects table still matches its run record."""
        return verify_run_record(self._effects, self._run)


def book_pnl(
    holdings: pd.DataFrame,
    prices: pd.DataFrame,
    trades: pd.DataFrame,
    cashflows: pd.DataFrame,
    *,
    book: str,
    base_currency: str,
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None = None,
    on_missing: str = "raise",
) -> BookPnlReport:
    """Compute independent base-currency P&L for one book.

    Parameters
    ----------
    holdings :
        Start-of-period holdings indexed by identifier.
    prices :
        Start and end local prices and FX rates, indexed by identifier.
    trades :
        Signed trades. Quantity is positive for a buy and negative for a
        sell. The index is a unique trade identifier.
    cashflows :
        Income and fee rows. Amounts are non-negative. ``kind`` is
        ``income`` or ``fee``.
    book :
        ``live``, ``target``, or ``simulated``.
    base_currency :
        Three-letter base currency.
    as_of :
        Snapshot date or timezone-aware timestamp.
    timestamp :
        Caller-supplied timezone-aware UTC timestamp for the run record.
    parameters :
        Optional run-record parameters. ``conventions`` and ``seed`` are
        filled when omitted.
    on_missing :
        ``raise`` or ``propagate``.
    """
    policy = check_on_missing(on_missing)
    book_label = _book_label(book)
    base = require_currency_code(base_currency, label="base_currency")
    as_of_norm = as_of_value(as_of)
    holdings_table = _canonical_holdings(holdings, on_missing=policy)
    prices_table = _canonical_prices(prices, on_missing=policy, base_currency=base)
    trades_table = _canonical_trades(trades, on_missing=policy, base_currency=base)
    cash_table = _canonical_cashflows(cashflows, on_missing=policy, base_currency=base)
    detail, total = _compute_book_pnl(
        holdings_table,
        prices_table,
        trades_table,
        cash_table,
        on_missing=policy,
        base_currency=base,
    )
    summary = pd.DataFrame(
        {
            "book": [book_label],
            "pnl": [total],
            "base_currency": [base],
        },
        index=pd.Index([book_label], name="book"),
    )
    stamp_units(detail, _DETAIL_UNITS)
    stamp_units(summary, _BOOK_UNITS)
    params = require_parameters(parameters, conventions=_CONVENTIONS)
    params.update(
        {
            "book": book_label,
            "base_currency": base,
            "as_of": snapshot_label(as_of_norm),
            "on_missing": policy,
        }
    )
    input_hashes = {
        "holdings": hash_table(holdings_table),
        "prices": hash_table(prices_table),
        "trades": hash_table(trades_table),
        "cashflows": hash_table(cash_table),
    }
    attached_detail, _ = attach_output(
        detail,
        timestamp=timestamp,
        parameters=params,
        input_hashes=input_hashes,
        as_of=as_of_norm,
        on_missing=policy,
    )
    attached_summary, record = attach_output(
        summary,
        timestamp=timestamp,
        parameters=params,
        input_hashes=input_hashes,
        as_of=as_of_norm,
        on_missing=policy,
    )
    return BookPnlReport(
        _book=book_label,
        _pnl=total,
        _detail=attached_detail,
        _summary=attached_summary,
        _run=record,
        _base_currency=base,
        _on_missing=policy,
    )


def pnl_attribution(
    live_holdings: pd.DataFrame,
    live_prices: pd.DataFrame,
    live_trades: pd.DataFrame,
    live_cashflows: pd.DataFrame,
    target_holdings: pd.DataFrame,
    target_prices: pd.DataFrame,
    target_trades: pd.DataFrame,
    target_cashflows: pd.DataFrame,
    simulated_holdings: pd.DataFrame,
    simulated_prices: pd.DataFrame,
    simulated_trades: pd.DataFrame,
    simulated_cashflows: pd.DataFrame,
    ledger: Mapping[str, object],
    *,
    base_currency: str,
    tolerance: object,
    simulation_assumptions: Mapping[str, object],
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None = None,
    on_missing: str = "raise",
) -> PnlAttributionReport:
    """Attribute live P&L into target, simulation-friction, and live-slippage effects.

    The simulated book is the target executed under ``simulation_assumptions``
    (``fill_price``, ``costs``, and ``timing``). Ledger P&L is
    ``NAV_end − NAV_start − net_flows`` in the base currency. The
    ``unexplained`` row is ``ledger_pnl − live_pnl`` and is never absorbed
    into an effect.
    """
    policy = check_on_missing(on_missing)
    base = require_currency_code(base_currency, label="base_currency")
    declared_tolerance = require_tolerance(tolerance)
    assumptions = _simulation_assumptions(simulation_assumptions)
    as_of_norm = as_of_value(as_of)
    live = book_pnl(
        live_holdings,
        live_prices,
        live_trades,
        live_cashflows,
        book="live",
        base_currency=base,
        as_of=as_of_norm,
        timestamp=timestamp,
        parameters=parameters,
        on_missing=policy,
    )
    target = book_pnl(
        target_holdings,
        target_prices,
        target_trades,
        target_cashflows,
        book="target",
        base_currency=base,
        as_of=as_of_norm,
        timestamp=timestamp,
        parameters=parameters,
        on_missing=policy,
    )
    simulated = book_pnl(
        simulated_holdings,
        simulated_prices,
        simulated_trades,
        simulated_cashflows,
        book="simulated",
        base_currency=base,
        as_of=as_of_norm,
        timestamp=timestamp,
        parameters=parameters,
        on_missing=policy,
    )
    ledger_pnl = _ledger_pnl(ledger, base_currency=base, on_missing=policy)
    target_pnl = target.pnl
    live_pnl = live.pnl
    simulated_pnl = simulated.pnl
    friction = simulated_pnl - target_pnl
    slippage = live_pnl - simulated_pnl
    telescoping = target_pnl + friction + slippage
    unexplained = ledger_pnl - live_pnl
    status = "reconciled" if abs(unexplained) <= declared_tolerance else "unexplained"
    books = pd.DataFrame(
        {
            "book": ["live", "target", "simulated"],
            "pnl": [live_pnl, target_pnl, simulated_pnl],
            "base_currency": [base, base, base],
        },
        index=pd.Index(["live", "target", "simulated"], name="book"),
    )
    effects = pd.DataFrame(
        {
            "effect": [
                "target_pnl",
                "simulation_friction",
                "live_slippage",
                "live_pnl",
                "telescoping_sum",
                "ledger_pnl",
                "unexplained",
            ],
            "amount": [
                target_pnl,
                friction,
                slippage,
                live_pnl,
                telescoping,
                ledger_pnl,
                unexplained,
            ],
            "base_currency": [base] * 7,
            "status": [
                "effect",
                "effect",
                "effect",
                "independent",
                "identity",
                "ledger",
                status,
            ],
        },
        index=pd.Index(
            [
                "target_pnl",
                "simulation_friction",
                "live_slippage",
                "live_pnl",
                "telescoping_sum",
                "ledger_pnl",
                "unexplained",
            ],
            name="effect",
        ),
    )
    stamp_units(books, _BOOK_UNITS)
    stamp_units(effects, _EFFECT_UNITS)
    params = require_parameters(parameters, conventions=_CONVENTIONS)
    params.update(
        {
            "base_currency": base,
            "tolerance": declared_tolerance,
            "as_of": snapshot_label(as_of_norm),
            "on_missing": policy,
            "simulation_assumptions": assumptions,
            "annualisation_factor": None,
            "return_unit": None,
        }
    )
    input_hashes = {
        "live": hash_table(live.summary),
        "target": hash_table(target.summary),
        "simulated": hash_table(simulated.summary),
        "ledger": hash_mapping(dict(ledger)),
        "simulation_assumptions": hash_mapping(assumptions),
    }
    attached_books, _ = attach_output(
        books,
        timestamp=timestamp,
        parameters=params,
        input_hashes=input_hashes,
        as_of=as_of_norm,
        on_missing=policy,
    )
    attached_effects, record = attach_output(
        effects,
        timestamp=timestamp,
        parameters=params,
        input_hashes=input_hashes,
        as_of=as_of_norm,
        on_missing=policy,
    )
    return PnlAttributionReport(
        _target_pnl=target_pnl,
        _simulation_friction=friction,
        _live_slippage=slippage,
        _live_pnl=live_pnl,
        _ledger_pnl=ledger_pnl,
        _unexplained=unexplained,
        _tolerance=declared_tolerance,
        _status=status,
        _effects=attached_effects,
        _books=attached_books,
        _run=record,
        _base_currency=base,
        _on_missing=policy,
    )


def _book_label(book: object) -> str:
    if not isinstance(book, str) or book not in {"live", "target", "simulated"}:
        raise TrackingError("book must be 'live', 'target', or 'simulated'")
    return book


def _simulation_assumptions(values: object) -> dict[str, str]:
    if not isinstance(values, Mapping):
        raise TypeError("simulation_assumptions must be a mapping")
    mapping = cast(Mapping[object, object], values)
    cleaned: dict[str, str] = {}
    for key in _REQUIRED_ASSUMPTIONS:
        if key not in mapping:
            raise TrackingError(f"simulation_assumptions must include {key}")
        item = mapping[key]
        if not isinstance(item, str) or not item.strip():
            raise TrackingError(f"simulation_assumptions[{key!r}] must be a non-empty string")
        cleaned[key] = item.strip()
    extra = [str(key) for key in mapping if str(key) not in _REQUIRED_ASSUMPTIONS]
    if extra:
        joined = ", ".join(sorted(extra))
        raise TrackingError(f"unknown simulation_assumptions keys: {joined}")
    return cleaned


def _canonical_holdings(
    table: pd.DataFrame, *, on_missing: Literal["raise", "propagate"]
) -> pd.DataFrame:
    frozen = copy_frame(HOLDINGS_SPEC.validate(table, on_missing=on_missing))
    labels = [
        canonical_identifier(identifier, kind)
        for identifier, kind in zip(frozen.index, frozen["identifier_kind"], strict=True)
    ]
    frozen.index = pd.Index(labels, name="identifier")
    if not bool(frozen.index.is_unique):
        raise AlignmentError("holdings identifier labels must be unique after canonicalisation")
    return frozen.sort_index()


def _canonical_prices(
    table: pd.DataFrame,
    *,
    on_missing: Literal["raise", "propagate"],
    base_currency: str,
) -> pd.DataFrame:
    frozen = copy_frame(PRICES_SPEC.validate(table, on_missing=on_missing))
    labels = [
        canonical_identifier(identifier, kind)
        for identifier, kind in zip(frozen.index, frozen["identifier_kind"], strict=True)
    ]
    frozen.index = pd.Index(labels, name="identifier")
    if not bool(frozen.index.is_unique):
        raise AlignmentError("prices identifier labels must be unique after canonicalisation")
    frozen = frozen.sort_index()
    for identifier, currency_value, price_start, price_end, fx_start, fx_end in zip(
        frozen.index.tolist(),
        frozen["currency"].tolist(),
        frozen["price_start"].tolist(),
        frozen["price_end"].tolist(),
        frozen["fx_start"].tolist(),
        frozen["fx_end"].tolist(),
        strict=True,
    ):
        currency = require_currency_code(currency_value, label="currency")
        _check_price(price_start, label=f"price_start[{identifier}]", on_missing=on_missing)
        _check_price(price_end, label=f"price_end[{identifier}]", on_missing=on_missing)
        _check_fx(
            fx_start,
            currency=currency,
            base_currency=base_currency,
            label=f"fx_start[{identifier}]",
            on_missing=on_missing,
        )
        _check_fx(
            fx_end,
            currency=currency,
            base_currency=base_currency,
            label=f"fx_end[{identifier}]",
            on_missing=on_missing,
        )
    return frozen


def _canonical_trades(
    table: pd.DataFrame,
    *,
    on_missing: Literal["raise", "propagate"],
    base_currency: str,
) -> pd.DataFrame:
    frozen = copy_frame(TRADES_SPEC.validate(table, on_missing=on_missing))
    identifiers: list[str] = []
    for identifier, kind in zip(frozen["identifier"], frozen["identifier_kind"], strict=True):
        identifiers.append(canonical_identifier(identifier, kind))
    frozen["identifier"] = identifiers
    for trade_id, currency_value, quantity, exec_price, fx_exec in zip(
        frozen.index.tolist(),
        frozen["currency"].tolist(),
        frozen["quantity"].tolist(),
        frozen["exec_price"].tolist(),
        frozen["fx_exec"].tolist(),
        strict=True,
    ):
        currency = require_currency_code(currency_value, label="currency")
        require_numeric_cell(quantity, label=f"quantity[{trade_id}]", on_missing=on_missing)
        _check_price(exec_price, label=f"exec_price[{trade_id}]", on_missing=on_missing)
        _check_fx(
            fx_exec,
            currency=currency,
            base_currency=base_currency,
            label=f"fx_exec[{trade_id}]",
            on_missing=on_missing,
        )
    return frozen.sort_index()


def _canonical_cashflows(
    table: pd.DataFrame,
    *,
    on_missing: Literal["raise", "propagate"],
    base_currency: str,
) -> pd.DataFrame:
    frozen = copy_frame(CASHFLOWS_SPEC.validate(table, on_missing=on_missing))
    for cashflow_id, kind, amount_value, currency_value, fx_rate in zip(
        frozen.index.tolist(),
        frozen["kind"].tolist(),
        frozen["amount"].tolist(),
        frozen["currency"].tolist(),
        frozen["fx_rate"].tolist(),
        strict=True,
    ):
        if kind not in {"income", "fee"}:
            raise TrackingError("cashflow kind must be 'income' or 'fee'")
        amount = require_numeric_cell(
            amount_value, label=f"amount[{cashflow_id}]", on_missing=on_missing
        )
        if not is_missing(amount) and amount < 0.0:
            raise TrackingError("cashflow amount must be non-negative")
        currency = require_currency_code(currency_value, label="currency")
        _check_fx(
            fx_rate,
            currency=currency,
            base_currency=base_currency,
            label=f"fx_rate[{cashflow_id}]",
            on_missing=on_missing,
        )
    return frozen.sort_index()


def _check_price(value: object, *, label: str, on_missing: Literal["raise", "propagate"]) -> float:
    number = require_numeric_cell(value, label=label, on_missing=on_missing)
    if is_missing(number):
        return number
    if number <= 0.0:
        raise ValueError(f"{label} must be positive")
    return number


def _check_fx(
    value: object,
    *,
    currency: str,
    base_currency: str,
    label: str,
    on_missing: Literal["raise", "propagate"],
) -> float:
    number = require_numeric_cell(value, label=label, on_missing=on_missing)
    if is_missing(number):
        return number
    rate = require_positive_number(number, label=label)
    if currency == base_currency and rate != 1.0:
        raise CurrencyError(f"{label} must be 1.0 when currency equals the base currency")
    return rate


def _compute_book_pnl(
    holdings: pd.DataFrame,
    prices: pd.DataFrame,
    trades: pd.DataFrame,
    cashflows: pd.DataFrame,
    *,
    on_missing: Literal["raise", "propagate"],
    base_currency: str,
) -> tuple[pd.DataFrame, float]:
    holding_ids = [str(label) for label in holdings.index.tolist()]
    trade_ids = [str(label) for label in trades["identifier"].tolist()]
    identifiers = sorted(set(holding_ids) | set(trade_ids))
    if identifiers:
        align_by_identifier(prices, identifiers)
    price_lookup = {
        str(identifier): {
            "currency": currency,
            "price_start": price_start,
            "price_end": price_end,
            "fx_start": fx_start,
            "fx_end": fx_end,
        }
        for identifier, currency, price_start, price_end, fx_start, fx_end in zip(
            prices.index.tolist(),
            prices["currency"].tolist(),
            prices["price_start"].tolist(),
            prices["price_end"].tolist(),
            prices["fx_start"].tolist(),
            prices["fx_end"].tolist(),
            strict=True,
        )
    }
    holding_lookup = {
        str(identifier): {"quantity": quantity, "currency": currency}
        for identifier, quantity, currency in zip(
            holdings.index.tolist(),
            holdings["quantity"].tolist(),
            holdings["currency"].tolist(),
            strict=True,
        )
    }
    trade_lookup: dict[str, list[dict[str, object]]] = {
        identifier: [] for identifier in identifiers
    }
    for trade_id, identifier, quantity, exec_price, currency, fx_exec in zip(
        trades.index.tolist(),
        trades["identifier"].tolist(),
        trades["quantity"].tolist(),
        trades["exec_price"].tolist(),
        trades["currency"].tolist(),
        trades["fx_exec"].tolist(),
        strict=True,
    ):
        trade_lookup[str(identifier)].append(
            {
                "trade_id": trade_id,
                "quantity": quantity,
                "exec_price": exec_price,
                "currency": currency,
                "fx_exec": fx_exec,
            }
        )
    rows: list[dict[str, object]] = []
    missing_total = False
    total = 0.0
    for identifier in identifiers:
        price_row = price_lookup[identifier]
        currency = require_currency_code(price_row["currency"], label="currency")
        if identifier in holding_lookup:
            holding = holding_lookup[identifier]
            holding_currency = require_currency_code(holding["currency"], label="currency")
            if holding_currency != currency:
                raise CurrencyError(
                    f"holdings currency {holding_currency} does not match prices currency "
                    f"{currency} for {identifier}"
                )
            quantity = require_numeric_cell(
                holding["quantity"], label=f"quantity[{identifier}]", on_missing=on_missing
            )
        else:
            quantity = 0.0
        price_start = require_numeric_cell(
            price_row["price_start"], label=f"price_start[{identifier}]", on_missing=on_missing
        )
        price_end = require_numeric_cell(
            price_row["price_end"], label=f"price_end[{identifier}]", on_missing=on_missing
        )
        fx_start = require_numeric_cell(
            price_row["fx_start"], label=f"fx_start[{identifier}]", on_missing=on_missing
        )
        fx_end = require_numeric_cell(
            price_row["fx_end"], label=f"fx_end[{identifier}]", on_missing=on_missing
        )
        mark = _translated_mark(quantity, price_start, price_end, fx_start, fx_end)
        trade_pnl = 0.0
        for trade in trade_lookup[identifier]:
            trade_id = trade["trade_id"]
            trade_currency = require_currency_code(trade["currency"], label="currency")
            if trade_currency != currency:
                raise CurrencyError(
                    f"trade currency {trade_currency} does not match prices currency "
                    f"{currency} for {identifier}"
                )
            trade_qty = require_numeric_cell(
                trade["quantity"], label=f"quantity[{trade_id}]", on_missing=on_missing
            )
            exec_price = require_numeric_cell(
                trade["exec_price"], label=f"exec_price[{trade_id}]", on_missing=on_missing
            )
            fx_exec = require_numeric_cell(
                trade["fx_exec"], label=f"fx_exec[{trade_id}]", on_missing=on_missing
            )
            contribution = _translated_trade(trade_qty, exec_price, price_end, fx_exec, fx_end)
            if is_missing(contribution):
                trade_pnl = float("nan")
                break
            trade_pnl += contribution
        if is_missing(mark) or is_missing(trade_pnl):
            missing_total = True
            pnl = float("nan")
        else:
            pnl = mark + trade_pnl
            total += pnl
        rows.append(
            {
                "identifier": identifier,
                "currency": currency,
                "mark_pnl": mark,
                "trade_pnl": trade_pnl,
                "income": 0.0,
                "fees": 0.0,
                "pnl": pnl,
            }
        )
    income = 0.0
    fees = 0.0
    for cashflow_id, kind, amount_value, fx_value in zip(
        cashflows.index.tolist(),
        cashflows["kind"].tolist(),
        cashflows["amount"].tolist(),
        cashflows["fx_rate"].tolist(),
        strict=True,
    ):
        amount = require_numeric_cell(
            amount_value, label=f"amount[{cashflow_id}]", on_missing=on_missing
        )
        fx_rate = require_numeric_cell(
            fx_value, label=f"fx_rate[{cashflow_id}]", on_missing=on_missing
        )
        if is_missing(amount) or is_missing(fx_rate):
            missing_total = True
            continue
        translated = amount * fx_rate
        if kind == "income":
            income += translated
        else:
            fees += translated
    if missing_total:
        if on_missing == "raise":
            raise MissingDataError("pnl")
        total = float("nan")
    else:
        total = total + income - fees
    if rows:
        rows[0]["income"] = income if not missing_total else float("nan")
        rows[0]["fees"] = fees if not missing_total else float("nan")
        if not missing_total:
            first_pnl = rows[0]["pnl"]
            if isinstance(first_pnl, bool) or not isinstance(first_pnl, (int, float)):
                raise TrackingError("identifier P&L must be numeric")
            rows[0]["pnl"] = float(first_pnl) + income - fees
    detail = pd.DataFrame(rows)
    if detail.empty:
        detail = pd.DataFrame(
            columns=["currency", "mark_pnl", "trade_pnl", "income", "fees", "pnl"]
        )
        detail.index = pd.Index([], name="identifier")
    else:
        detail = detail.set_index("identifier")
        detail.index.name = "identifier"
        detail = detail.sort_index()
    _ = base_currency
    return detail, total


def _translated_mark(
    quantity: float,
    price_start: float,
    price_end: float,
    fx_start: float,
    fx_end: float,
) -> float:
    if any(is_missing(value) for value in (quantity, price_start, price_end, fx_start, fx_end)):
        return float("nan")
    return quantity * (price_end * fx_end - price_start * fx_start)


def _translated_trade(
    quantity: float,
    exec_price: float,
    price_end: float,
    fx_exec: float,
    fx_end: float,
) -> float:
    if any(is_missing(value) for value in (quantity, exec_price, price_end, fx_exec, fx_end)):
        return float("nan")
    return quantity * (price_end * fx_end - exec_price * fx_exec)


def _ledger_pnl(
    ledger: object,
    *,
    base_currency: str,
    on_missing: Literal["raise", "propagate"],
) -> float:
    if not isinstance(ledger, Mapping):
        raise TypeError("ledger must be a mapping")
    mapping = cast(Mapping[object, object], ledger)
    required = ("nav_start", "nav_end", "net_flows", "currency")
    missing = [key for key in required if key not in mapping]
    if missing:
        joined = ", ".join(missing)
        raise TrackingError(f"ledger must include {joined}")
    currency = require_currency_code(mapping["currency"], label="ledger currency")
    if currency != base_currency:
        raise CurrencyError("ledger currency must equal the base currency")
    nav_start = require_numeric_cell(mapping["nav_start"], label="nav_start", on_missing=on_missing)
    nav_end = require_numeric_cell(mapping["nav_end"], label="nav_end", on_missing=on_missing)
    net_flows = require_numeric_cell(mapping["net_flows"], label="net_flows", on_missing=on_missing)
    if any(is_missing(value) for value in (nav_start, nav_end, net_flows)):
        if on_missing == "raise":
            raise MissingDataError("ledger")
        return float("nan")
    return nav_end - nav_start - net_flows
