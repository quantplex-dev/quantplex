"""Frozen factor-model bundle with explicit units and annualisation.

A :class:`FactorModelBundle` holds exposures, factor returns, factor
covariance, and specific risk. ``specific_risk`` stores volatility, not
variance: specific variance is ``specific_risk ** 2``.

Construction copies each table, canonicalises identifier labels, aligns
``specific_risk`` to the exposures identifiers, and rejects an asymmetric
or non-positive-semi-definite covariance. Return unit and the covariance
annualisation factor are declared on the bundle. Conversions are explicit
methods. Mixing declared units or horizons raises. Value magnitudes are
not used to guess a unit.

``annualisation_factor`` is the number of periods in a year for the
stored covariance: ``1`` means the covariance is already annual, and
``252`` means the covariance is a daily matrix.

:meth:`FactorModelBundle.total_risk` and
:meth:`FactorModelBundle.decompose` report variance and volatility. They
do not choose holdings. Per-factor figures are variance contributions
``x_k (F x)_k``, which sum to systematic variance. They are not Euler
volatility contributions ``x_k (F x)_k / sigma_total``.

When holdings are a :class:`~quantplex.risk.schema.positions.Positions`
snapshot, ``as_of`` must match the bundle. A plain weights table has no
``as_of`` and is not checked against the bundle date.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from quantplex.risk.schema.errors import (
    AlignmentError,
    AnnualisationError,
    CovarianceError,
    DuplicateIndexError,
    IdentifierError,
    MissingDataError,
    ReturnUnitError,
    SchemaError,
)
from quantplex.risk.schema.ids import IdentifierKind, validate_identifier
from quantplex.risk.schema.positions import Positions
from quantplex.risk.schema.provenance import (
    RunRecord,
    attach_run_record,
    hash_table,
    snapshot_as_of,
    verify_run_record,
)
from quantplex.risk.schema.tables import (
    UNIT_ATTR,
    ColumnSpec,
    TableSpec,
    Unit,
    check_on_missing,
    copy_frame,
    normalize_as_of,
    require_compatible_as_of,
)

_SYMMETRY_RTOL = 1e-10
_PSD_RTOL = 1e-10
_VARIANCE_RTOL = 1e-10
_PERCENT_PER_DECIMAL = 100.0
_WEIGHT_ABS_LIMIT = 5.0
_MIN_ANNUALISATION = 1e-6
_MAX_ANNUALISATION = 1e6


class ReturnUnit(StrEnum):
    """Return unit declared by a factor-model bundle.

    ``DECIMAL`` stores a return of one percent as ``0.01``. ``PERCENT``
    stores the same return as ``1.0``. The two units are never mixed.
    Enforcement uses the declared unit, not the magnitude of the values.
    """

    DECIMAL = "decimal"
    PERCENT = "percent"


def specific_risk_spec(return_unit: ReturnUnit | str = ReturnUnit.DECIMAL) -> TableSpec:
    """Return the specific-risk contract for ``return_unit``.

    The stored quantity is volatility, not variance.
    """
    return TableSpec(
        name="specific_risk",
        columns=(
            ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
            ColumnSpec("specific_risk", "float64", False, _volatility_unit(return_unit)),
        ),
        index_unique=True,
        index_timezone=None,
        index_name="identifier",
    )


def exposures_spec(factors: Sequence[str]) -> TableSpec:
    """Return the exposures contract for ``factors``."""
    names = _factor_names(factors)
    columns = [ColumnSpec("identifier_kind", "string", False, Unit.LABEL)]
    columns.extend(ColumnSpec(name, "float64", False, Unit.FACTOR_EXPOSURE) for name in names)
    return TableSpec(
        name="exposures",
        columns=tuple(columns),
        index_unique=True,
        index_timezone=None,
        index_name="identifier",
    )


def factor_returns_spec(factors: Sequence[str], *, return_unit: ReturnUnit | str) -> TableSpec:
    """Return the factor-returns contract for ``factors``."""
    unit = _return_column_unit(return_unit)
    names = _factor_names(factors)
    return TableSpec(
        name="factor_returns",
        columns=tuple(ColumnSpec(name, "float64", False, unit) for name in names),
        index_unique=True,
        index_timezone=None,
        index_name="date",
    )


def factor_covariance_spec(
    factors: Sequence[str], *, return_unit: ReturnUnit | str = ReturnUnit.DECIMAL
) -> TableSpec:
    """Return the factor-covariance contract for ``factors``."""
    names = _factor_names(factors)
    unit = _variance_unit(return_unit)
    return TableSpec(
        name="factor_covariance",
        columns=tuple(ColumnSpec(name, "float64", False, unit) for name in names),
        index_unique=True,
        index_timezone=None,
        index_name="factor",
    )


@dataclass(frozen=True, eq=False)
class FactorRiskReport:
    """Read-only factor-risk measurement.

    ``summary`` carries the variance and volatility totals. ``contributions``
    is present on a decomposition and holds one variance contribution per
    factor. Both tables carry a :class:`RunRecord`.
    """

    _total_variance: float
    _total_volatility: float
    _systematic_variance: float
    _specific_variance: float
    _systematic_volatility: float
    _specific_volatility: float
    _summary: pd.DataFrame
    _contributions: pd.DataFrame | None
    _run: RunRecord
    _return_unit: ReturnUnit
    _annualisation_factor: float

    @property
    def total_variance(self) -> float:
        """Total variance at the bundle horizon."""
        return self._total_variance

    @property
    def total_volatility(self) -> float:
        """Total volatility at the bundle horizon."""
        return self._total_volatility

    @property
    def systematic_variance(self) -> float:
        """Systematic variance ``x' F x``."""
        return self._systematic_variance

    @property
    def specific_variance(self) -> float:
        """Sum of squared holding-level specific risk."""
        return self._specific_variance

    @property
    def systematic_volatility(self) -> float:
        """Square root of :attr:`systematic_variance`."""
        return self._systematic_volatility

    @property
    def specific_volatility(self) -> float:
        """Square root of :attr:`specific_variance`."""
        return self._specific_volatility

    @property
    def summary(self) -> pd.DataFrame:
        """Defensive copy of the summary table, including the run record."""
        return copy_frame(self._summary)

    @property
    def contributions(self) -> pd.DataFrame | None:
        """Defensive copy of per-factor variance contributions, or ``None``."""
        if self._contributions is None:
            return None
        return copy_frame(self._contributions)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`summary`."""
        return self._run

    @property
    def return_unit(self) -> ReturnUnit:
        """Return unit of the reported figures."""
        return self._return_unit

    @property
    def annualisation_factor(self) -> float:
        """Annualisation factor of the reported figures."""
        return self._annualisation_factor

    def verify(self) -> RunRecord:
        """Check that the summary table still matches its run record."""
        record = verify_run_record(self._summary, self._run)
        if self._contributions is not None:
            verify_run_record(self._contributions)
        return record


@dataclass(frozen=True, eq=False)
class FactorModelBundle:
    """Immutable factor-model snapshot.

    Construct with :meth:`from_tables`. Stored frames are frozen copies.
    Accessors return fresh copies. ``specific_risk`` is volatility.
    """

    _as_of: date | pd.Timestamp
    _exposures: pd.DataFrame
    _factor_returns: pd.DataFrame
    _factor_covariance: pd.DataFrame
    _specific_risk: pd.DataFrame
    _factors: tuple[str, ...]
    _return_unit: ReturnUnit
    _annualisation_factor: float
    _run: RunRecord
    _on_missing: Literal["raise", "propagate"]

    @classmethod
    def from_tables(
        cls,
        *,
        exposures: pd.DataFrame,
        factor_returns: pd.DataFrame,
        factor_covariance: pd.DataFrame,
        specific_risk: pd.DataFrame,
        as_of: object,
        return_unit: ReturnUnit | str,
        annualisation_factor: float,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
        on_missing: str = "raise",
    ) -> FactorModelBundle:
        """Validate the four tables and return a frozen bundle.

        Parameters
        ----------
        exposures :
            Factor loadings indexed by identifier.
        factor_returns :
            Factor return history indexed by timezone-naive date.
        factor_covariance :
            Square factor covariance. Must be symmetric and positive
            semi-definite.
        specific_risk :
            Specific volatility indexed by identifier. This is not variance.
        as_of :
            :class:`datetime.date` or timezone-aware timestamp.
        return_unit :
            ``decimal`` or ``percent``. Declared, never inferred from
            magnitudes.
        annualisation_factor :
            Periods per year of the stored covariance. ``1`` means the
            covariance is already annualised. ``252`` means the covariance
            is a daily matrix.
        timestamp :
            Caller-supplied timezone-aware UTC timestamp for the run record.
        parameters :
            Must include ``conventions`` and ``seed``.
        input_hashes :
            Optional input checksums.
        on_missing :
            Recorded policy. Bundle tables are non-nullable, so a missing
            value is rejected at construction for both ``raise`` and
            ``propagate``. Measurement applies the policy to holdings
            weights.
        """
        policy = check_on_missing(on_missing)
        as_of_value = normalize_as_of(as_of)
        unit = parse_return_unit(return_unit)
        factor = parse_annualisation_factor(annualisation_factor)
        names = _covariance_factors(factor_covariance)
        cov_spec = factor_covariance_spec(names, return_unit=unit)
        exp_spec = exposures_spec(names)
        ret_spec = factor_returns_spec(names, return_unit=unit)
        spec_spec = specific_risk_spec(unit)
        canonical_exp = _canonical_identifier_table(exposures, table_name="exposures")
        canonical_spec = _canonical_identifier_table(specific_risk, table_name="specific_risk")
        frozen_cov = cov_spec.validate(factor_covariance, on_missing=policy)
        frozen_exp = exp_spec.validate(canonical_exp, on_missing=policy)
        frozen_ret = ret_spec.validate(factor_returns, on_missing=policy)
        frozen_ret = _canonical_factor_return_dates(frozen_ret)
        frozen_spec = spec_spec.validate(canonical_spec, on_missing=policy)
        frozen_spec = _align_specific_risk(frozen_exp, frozen_spec)
        _stamp_units(frozen_cov, cov_spec)
        _stamp_units(frozen_exp, exp_spec)
        _stamp_units(frozen_ret, ret_spec)
        _stamp_units(frozen_spec, spec_spec)
        _validate_identifiers(frozen_exp, table_name="exposures")
        _validate_identifiers(frozen_spec, table_name="specific_risk")
        _validate_alignment(frozen_exp, frozen_ret, frozen_cov, frozen_spec, names)
        _validate_factor_return_dates(frozen_ret, as_of_value)
        _validate_covariance(frozen_cov, names)
        _validate_specific_risk(frozen_spec)
        hashes = _bundle_hashes(
            frozen_exp,
            frozen_ret,
            frozen_cov,
            frozen_spec,
            extra=input_hashes,
        )
        record_parameters = _record_parameters(
            parameters, return_unit=unit, annualisation_factor=factor
        )
        as_of_text = snapshot_as_of(as_of_value)
        record = RunRecord.build(
            frozen_exp,
            timestamp=timestamp,
            parameters=record_parameters,
            input_hashes=hashes,
            as_of=as_of_text,
            contract="table",
            on_missing=policy,
        )
        return cls(
            _as_of=as_of_value,
            _exposures=attach_run_record(frozen_exp, record),
            _factor_returns=_attach_table_record(
                frozen_ret,
                timestamp=timestamp,
                parameters=record_parameters,
                input_hashes=hashes,
                as_of=as_of_text,
                on_missing=policy,
            ),
            _factor_covariance=_attach_table_record(
                frozen_cov,
                timestamp=timestamp,
                parameters=record_parameters,
                input_hashes=hashes,
                as_of=as_of_text,
                on_missing=policy,
            ),
            _specific_risk=_attach_table_record(
                frozen_spec,
                timestamp=timestamp,
                parameters=record_parameters,
                input_hashes=hashes,
                as_of=as_of_text,
                on_missing=policy,
            ),
            _factors=names,
            _return_unit=unit,
            _annualisation_factor=factor,
            _run=record,
            _on_missing=policy,
        )

    @property
    def as_of(self) -> date | pd.Timestamp:
        """Snapshot date or timezone-aware timestamp."""
        return self._as_of

    @property
    def exposures(self) -> pd.DataFrame:
        """Defensive copy of the exposures table."""
        return copy_frame(self._exposures)

    @property
    def factor_returns(self) -> pd.DataFrame:
        """Defensive copy of the factor-returns table."""
        return copy_frame(self._factor_returns)

    @property
    def factor_covariance(self) -> pd.DataFrame:
        """Defensive copy of the factor-covariance table."""
        return copy_frame(self._factor_covariance)

    @property
    def specific_risk(self) -> pd.DataFrame:
        """Defensive copy of the specific-risk table.

        Values are volatility, not variance.
        """
        return copy_frame(self._specific_risk)

    @property
    def factors(self) -> tuple[str, ...]:
        """Factor names, in covariance order."""
        return self._factors

    @property
    def return_unit(self) -> ReturnUnit:
        """Declared return unit."""
        return self._return_unit

    @property
    def annualisation_factor(self) -> float:
        """Declared covariance annualisation factor, in periods per year."""
        return self._annualisation_factor

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`exposures`."""
        return self._run

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy used by holdings-weight aggregations."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that stored tables still match their run records."""
        verify_run_record(self._exposures, self._run)
        verify_run_record(self._factor_returns)
        verify_run_record(self._factor_covariance)
        verify_run_record(self._specific_risk)
        return self._run

    def validate(self) -> None:
        """Re-check alignment, units, symmetry, and positive semi-definiteness."""
        names = self._factors
        _validate_alignment(
            self._exposures,
            self._factor_returns,
            self._factor_covariance,
            self._specific_risk,
            names,
        )
        _validate_factor_return_dates(self._factor_returns, self._as_of)
        _validate_covariance(self._factor_covariance, names)
        _validate_specific_risk(self._specific_risk)
        _check_declared_units(
            self._factor_returns,
            factor_returns_spec(names, return_unit=self._return_unit),
        )
        _check_declared_units(
            self._factor_covariance,
            factor_covariance_spec(names, return_unit=self._return_unit),
        )
        _check_declared_units(self._exposures, exposures_spec(names))
        _check_declared_units(self._specific_risk, specific_risk_spec(self._return_unit))

    def require_conventions(
        self,
        *,
        return_unit: ReturnUnit | str,
        annualisation_factor: float,
    ) -> None:
        """Raise when ``return_unit`` or ``annualisation_factor`` does not match."""
        unit = parse_return_unit(return_unit)
        factor = parse_annualisation_factor(annualisation_factor)
        if unit is not self._return_unit:
            raise ReturnUnitError(
                f"return unit must be {self._return_unit.value}, got {unit.value}"
            )
        if factor != self._annualisation_factor:
            raise AnnualisationError(
                f"annualisation factor must be {self._annualisation_factor}, got {factor}"
            )

    def convert_return_unit(
        self,
        target: ReturnUnit | str,
        *,
        timestamp: object,
        parameters: Mapping[str, Any],
    ) -> FactorModelBundle:
        """Return a bundle expressed in ``target``.

        Decimal to percent multiplies returns and specific volatility by
        100 and covariance by 10_000. The reverse divides by those factors.
        The conversion is explicit.
        """
        unit = parse_return_unit(target)
        if unit is self._return_unit:
            scale_return = 1.0
        elif self._return_unit is ReturnUnit.DECIMAL and unit is ReturnUnit.PERCENT:
            scale_return = _PERCENT_PER_DECIMAL
        elif self._return_unit is ReturnUnit.PERCENT and unit is ReturnUnit.DECIMAL:
            scale_return = 1.0 / _PERCENT_PER_DECIMAL
        else:
            raise ReturnUnitError(f"cannot convert {self._return_unit.value} to {unit.value}")
        returns = copy_frame(self._factor_returns)
        covariance = copy_frame(self._factor_covariance)
        specific = copy_frame(self._specific_risk)
        returns.loc[:, list(self._factors)] = returns.loc[:, list(self._factors)] * scale_return
        covariance.loc[:, list(self._factors)] = (
            covariance.loc[:, list(self._factors)] * scale_return * scale_return
        )
        specific["specific_risk"] = specific["specific_risk"] * scale_return
        returns.attrs.pop(UNIT_ATTR, None)
        covariance.attrs.pop(UNIT_ATTR, None)
        specific.attrs.pop(UNIT_ATTR, None)
        return FactorModelBundle.from_tables(
            exposures=copy_frame(self._exposures),
            factor_returns=returns,
            factor_covariance=covariance,
            specific_risk=specific,
            as_of=self._as_of,
            return_unit=unit,
            annualisation_factor=self._annualisation_factor,
            timestamp=timestamp,
            parameters=parameters,
            input_hashes={"source": self._run.table_hash},
            on_missing=self._on_missing,
        )

    def convert_annualisation(
        self,
        target: float,
        *,
        timestamp: object,
        parameters: Mapping[str, Any],
    ) -> FactorModelBundle:
        """Return a bundle whose covariance uses annualisation factor ``target``.

        Variance is scaled by ``current / target``. Specific volatility is
        scaled by the square root of that ratio. Factor returns stay in
        their stored period unit. The conversion is explicit.
        """
        factor = parse_annualisation_factor(target)
        scale = self._annualisation_factor / factor
        covariance = copy_frame(self._factor_covariance)
        specific = copy_frame(self._specific_risk)
        covariance.loc[:, list(self._factors)] = covariance.loc[:, list(self._factors)] * scale
        specific["specific_risk"] = specific["specific_risk"] * math.sqrt(scale)
        covariance.attrs.pop(UNIT_ATTR, None)
        specific.attrs.pop(UNIT_ATTR, None)
        return FactorModelBundle.from_tables(
            exposures=copy_frame(self._exposures),
            factor_returns=copy_frame(self._factor_returns),
            factor_covariance=covariance,
            specific_risk=specific,
            as_of=self._as_of,
            return_unit=self._return_unit,
            annualisation_factor=factor,
            timestamp=timestamp,
            parameters=parameters,
            input_hashes={"source": self._run.table_hash},
            on_missing=self._on_missing,
        )

    def total_risk(
        self,
        holdings: Positions | pd.DataFrame,
        *,
        return_unit: ReturnUnit | str,
        annualisation_factor: float,
        timestamp: object,
        parameters: Mapping[str, Any],
        on_missing: str | None = None,
    ) -> FactorRiskReport:
        """Report total variance and volatility for ``holdings``.

        Systematic variance is ``x' F x``. Specific variance is the sum of
        squared holding-level specific risk. The caller must name the
        return unit and annualisation factor. A mismatch raises.
        """
        return self._measure(
            holdings,
            return_unit=return_unit,
            annualisation_factor=annualisation_factor,
            timestamp=timestamp,
            parameters=parameters,
            on_missing=on_missing,
            contributions=False,
        )

    def decompose(
        self,
        holdings: Positions | pd.DataFrame,
        *,
        return_unit: ReturnUnit | str,
        annualisation_factor: float,
        timestamp: object,
        parameters: Mapping[str, Any],
        on_missing: str | None = None,
    ) -> FactorRiskReport:
        """Report systematic, specific, and per-factor variance contributions.

        Factor variance contributions ``x_k (F x)_k`` sum to systematic
        variance. Systematic plus specific variance equals total variance.
        These are not Euler volatility contributions. This method reports.
        It does not choose holdings.
        """
        return self._measure(
            holdings,
            return_unit=return_unit,
            annualisation_factor=annualisation_factor,
            timestamp=timestamp,
            parameters=parameters,
            on_missing=on_missing,
            contributions=True,
        )

    def _measure(
        self,
        holdings: Positions | pd.DataFrame,
        *,
        return_unit: ReturnUnit | str,
        annualisation_factor: float,
        timestamp: object,
        parameters: Mapping[str, Any],
        on_missing: str | None,
        contributions: bool,
    ) -> FactorRiskReport:
        self.verify()
        self.validate()
        self.require_conventions(
            return_unit=return_unit,
            annualisation_factor=annualisation_factor,
        )
        policy = self._on_missing if on_missing is None else check_on_missing(on_missing)
        weights = _holding_weights(holdings, policy=policy, bundle_as_of=self._as_of)
        measured = _portfolio_risk(
            exposures=self._exposures,
            covariance=self._factor_covariance,
            specific_risk=self._specific_risk,
            weights=weights,
            factors=self._factors,
            on_missing=policy,
        )
        summary = _summary_table(measured, return_unit=self._return_unit)
        hashes = {
            "exposures": hash_table(self._exposures),
            "factor_covariance": hash_table(self._factor_covariance),
            "specific_risk": hash_table(self._specific_risk),
            "weights": hash_table(weights),
        }
        record_parameters = _record_parameters(
            parameters,
            return_unit=self._return_unit,
            annualisation_factor=self._annualisation_factor,
        )
        as_of_text = snapshot_as_of(self._as_of)
        record = RunRecord.build(
            summary,
            timestamp=timestamp,
            parameters=record_parameters,
            input_hashes=hashes,
            as_of=as_of_text,
            contract="table",
            on_missing=policy,
        )
        attached_summary = attach_run_record(summary, record)
        attached_contributions: pd.DataFrame | None = None
        if contributions:
            contrib = _contribution_table(
                measured, factors=self._factors, return_unit=self._return_unit
            )
            contrib_record = RunRecord.build(
                contrib,
                timestamp=timestamp,
                parameters=record_parameters,
                input_hashes=hashes,
                as_of=as_of_text,
                contract="table",
                on_missing=policy,
            )
            attached_contributions = attach_run_record(contrib, contrib_record)
        return FactorRiskReport(
            _total_variance=measured.total_variance,
            _total_volatility=measured.total_volatility,
            _systematic_variance=measured.systematic_variance,
            _specific_variance=measured.specific_variance,
            _systematic_volatility=measured.systematic_volatility,
            _specific_volatility=measured.specific_volatility,
            _summary=attached_summary,
            _contributions=attached_contributions,
            _run=record,
            _return_unit=self._return_unit,
            _annualisation_factor=self._annualisation_factor,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FactorModelBundle):
            return NotImplemented
        return (
            self._as_of == other._as_of
            and self._factors == other._factors
            and self._return_unit == other._return_unit
            and self._annualisation_factor == other._annualisation_factor
            and self._on_missing == other._on_missing
            and hash_table(self._exposures) == hash_table(other._exposures)
            and hash_table(self._factor_returns) == hash_table(other._factor_returns)
            and hash_table(self._factor_covariance) == hash_table(other._factor_covariance)
            and hash_table(self._specific_risk) == hash_table(other._specific_risk)
            and self._run == other._run
        )

    def __hash__(self) -> int:
        return hash(
            (
                self._run.record_hash,
                hash_table(self._exposures),
                hash_table(self._factor_returns),
                hash_table(self._factor_covariance),
                hash_table(self._specific_risk),
                snapshot_as_of(self._as_of),
                self._factors,
                self._return_unit.value,
                self._annualisation_factor,
                self._on_missing,
            )
        )


def parse_return_unit(value: object) -> ReturnUnit:
    """Return ``value`` as a :class:`ReturnUnit`."""
    if isinstance(value, ReturnUnit):
        return value
    if not isinstance(value, str) or not value:
        raise ReturnUnitError("return unit must be 'decimal' or 'percent'")
    try:
        return ReturnUnit(value.strip().lower())
    except ValueError as exc:
        raise ReturnUnitError(f"return unit must be 'decimal' or 'percent', got {value!r}") from exc


def parse_annualisation_factor(value: object) -> float:
    """Return ``value`` as a positive finite annualisation factor.

    ``numbers.Integral`` values, including ``numpy.int64``, are accepted.
    Absurd magnitudes such as ``1e-300`` and ``1e308`` are rejected.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise AnnualisationError("annualisation factor must be a positive finite number")
    factor = float(value)
    if not math.isfinite(factor) or factor < _MIN_ANNUALISATION or factor > _MAX_ANNUALISATION:
        raise AnnualisationError("annualisation factor must be a positive finite number")
    return factor


@dataclass(frozen=True)
class _MeasuredRisk:
    total_variance: float
    total_volatility: float
    systematic_variance: float
    specific_variance: float
    systematic_volatility: float
    specific_volatility: float
    factor_exposure: tuple[float, ...]
    factor_contribution: tuple[float, ...]
    missing: bool


def _return_column_unit(return_unit: ReturnUnit | str) -> Unit:
    unit = parse_return_unit(return_unit)
    if unit is ReturnUnit.PERCENT:
        return Unit.PERCENT_RETURN
    return Unit.DECIMAL_RETURN


def _variance_unit(return_unit: ReturnUnit | str) -> Unit:
    unit = parse_return_unit(return_unit)
    if unit is ReturnUnit.PERCENT:
        return Unit.PERCENT_VARIANCE
    return Unit.VARIANCE


def _volatility_unit(return_unit: ReturnUnit | str) -> Unit:
    unit = parse_return_unit(return_unit)
    if unit is ReturnUnit.PERCENT:
        return Unit.PERCENT_VOLATILITY
    return Unit.VOLATILITY


SPECIFIC_RISK_SPEC = specific_risk_spec(ReturnUnit.DECIMAL)


def _factor_names(factors: Sequence[str]) -> tuple[str, ...]:
    names = tuple(str(name) for name in factors)
    if not names:
        raise SchemaError("factor model must declare at least one factor")
    if any(not name for name in names):
        raise SchemaError("factor names must be non-empty")
    if len(names) != len(set(names)):
        raise SchemaError("factor names must be unique")
    reserved = {"identifier_kind", "identifier", "specific_risk", "date", "factor"}
    overlap = reserved.intersection(names)
    if overlap:
        joined = ", ".join(sorted(overlap))
        raise SchemaError(f"factor name collides with a reserved column: {joined}")
    return names


def _covariance_factors(frame: object) -> tuple[str, ...]:
    if not isinstance(frame, pd.DataFrame):
        raise SchemaError("factor covariance must be a pandas DataFrame")
    names = _factor_names([str(name) for name in frame.columns])
    index_names = tuple(str(label) for label in frame.index)
    if index_names != names:
        raise AlignmentError("factor covariance index labels must match its columns, in order")
    return names


def _stamp_units(frame: pd.DataFrame, spec: TableSpec) -> None:
    frame.attrs[UNIT_ATTR] = {
        column.name: column.unit.value if isinstance(column.unit, Unit) else str(column.unit)
        for column in spec.columns
    }


def _check_declared_units(frame: pd.DataFrame, spec: TableSpec) -> None:
    declared = frame.attrs.get(UNIT_ATTR)
    if not isinstance(declared, Mapping):
        raise SchemaError(f"table {spec.name!r}: column units must be declared")
    units = cast(Mapping[str, object], declared)
    for column in spec.columns:
        actual = units.get(column.name)
        expected = column.unit.value if isinstance(column.unit, Unit) else str(column.unit)
        if actual != expected:
            raise ReturnUnitError(
                f"column {column.name!r}: unit must be {expected}, got {actual!r}"
            )


def _canonical_identifier_table(table: pd.DataFrame, *, table_name: str) -> pd.DataFrame:
    copied = copy_frame(table)
    if "identifier_kind" not in copied.columns:
        raise SchemaError(f"{table_name}: column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError(f"{table_name} index labels must be identifier strings")
        try:
            scheme = IdentifierKind(str(kind))
        except ValueError as exc:
            raise IdentifierError(f"unknown identifier kind {kind!r}") from exc
        labels.append(validate_identifier(identifier, scheme).value)
    if len(labels) != len(set(labels)):
        raise DuplicateIndexError()
    copied.index = pd.Index(labels, name="identifier")
    return copied


def _align_specific_risk(exposures: pd.DataFrame, specific_risk: pd.DataFrame) -> pd.DataFrame:
    if set(map(str, exposures.index)) != set(map(str, specific_risk.index)):
        raise AlignmentError("exposures and specific risk must share the same identifiers")
    aligned = specific_risk.reindex(exposures.index)
    aligned.index.name = "identifier"
    for identifier in exposures.index:
        exposure_kind = str(exposures.loc[identifier, "identifier_kind"])
        specific_kind = str(aligned.loc[identifier, "identifier_kind"])
        if exposure_kind != specific_kind:
            raise AlignmentError(
                f"exposures and specific risk must use the same identifier_kind for {identifier}"
            )
    return aligned


def _validate_identifiers(table: pd.DataFrame, *, table_name: str) -> None:
    for identifier, kind in zip(table.index, table["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError(f"{table_name} index labels must be identifier strings")
        try:
            scheme = IdentifierKind(str(kind))
        except ValueError as exc:
            raise IdentifierError(f"unknown identifier kind {kind!r}") from exc
        canonical = validate_identifier(identifier, scheme).value
        if canonical != identifier:
            raise IdentifierError(f"{table_name} index labels must be stored canonically")


def _validate_alignment(
    exposures: pd.DataFrame,
    factor_returns: pd.DataFrame,
    covariance: pd.DataFrame,
    specific_risk: pd.DataFrame,
    factors: tuple[str, ...],
) -> None:
    exposure_ids = tuple(str(label) for label in exposures.index)
    specific_ids = tuple(str(label) for label in specific_risk.index)
    if exposure_ids != specific_ids:
        raise AlignmentError("exposures and specific risk must share identifiers in the same order")
    exposure_factors = tuple(str(name) for name in exposures.columns if name != "identifier_kind")
    return_factors = tuple(str(name) for name in factor_returns.columns)
    cov_columns = tuple(str(name) for name in covariance.columns)
    cov_index = tuple(str(name) for name in covariance.index)
    if exposure_factors != factors:
        raise AlignmentError("exposure factor names must match the covariance factors, in order")
    if return_factors != factors:
        raise AlignmentError("factor return names must match the covariance factors, in order")
    if cov_columns != factors or cov_index != factors:
        raise AlignmentError("factor covariance labels must match the declared factors, in order")
    if not isinstance(factor_returns.index, pd.DatetimeIndex):
        raise SchemaError("factor returns index must be a DatetimeIndex")


def _canonical_factor_return_dates(factor_returns: pd.DataFrame) -> pd.DataFrame:
    copied = copy_frame(factor_returns)
    index = pd.DatetimeIndex(copied.index)
    copied.index = pd.DatetimeIndex(index.astype("datetime64[ns]"), name=index.name or "date")
    return copied


def _validate_factor_return_dates(factor_returns: pd.DataFrame, as_of: date | pd.Timestamp) -> None:
    if factor_returns.empty:
        raise SchemaError("factor returns must be non-empty")
    index = factor_returns.index
    if not isinstance(index, pd.DatetimeIndex):
        raise SchemaError("factor returns index must be a DatetimeIndex")
    if not bool(index.normalize().equals(index)):
        raise SchemaError("factor returns dates must be midnight calendar dates")
    if not bool(index.is_monotonic_increasing):
        raise SchemaError("factor returns dates must be monotonic ascending")
    last = pd.Timestamp(index.max())
    as_of_day = as_of.date() if isinstance(as_of, pd.Timestamp) else as_of
    if last.date() > as_of_day:
        raise SchemaError("factor returns must not contain dates after as_of")


def _matrix_scale(matrix: np.ndarray) -> float:
    if matrix.size == 0:
        return 0.0
    return float(np.max(np.abs(matrix)))


def _validate_covariance(covariance: pd.DataFrame, factors: tuple[str, ...]) -> None:
    matrix = np.asarray(
        covariance.loc[list(factors), list(factors)].to_numpy(dtype=float),
        dtype=float,
    )
    if matrix.shape != (len(factors), len(factors)):
        raise CovarianceError("factor covariance must be square")
    if not np.isfinite(matrix).all():
        raise CovarianceError("factor covariance must be finite")
    scale = _matrix_scale(matrix)
    asymmetry = float(np.max(np.abs(matrix - matrix.T))) if matrix.size else 0.0
    if scale == 0.0:
        if asymmetry != 0.0:
            raise CovarianceError("factor covariance must be symmetric")
    elif asymmetry > _SYMMETRY_RTOL * scale:
        raise CovarianceError("factor covariance must be symmetric")
    eigenvalues = np.asarray(np.linalg.eigvalsh(matrix), dtype=float)
    if eigenvalues.size == 0:
        return
    max_eig = float(np.max(eigenvalues))
    min_eig = float(np.min(eigenvalues))
    eig_scale = max(abs(max_eig), abs(min_eig), scale)
    if eig_scale == 0.0:
        return
    if min_eig < -_PSD_RTOL * eig_scale:
        raise CovarianceError("factor covariance must be positive semi-definite")


def _validate_specific_risk(specific_risk: pd.DataFrame) -> None:
    values = specific_risk["specific_risk"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise SchemaError("specific risk must be finite")
    if bool((values < 0.0).any()):
        raise SchemaError("specific risk must be non-negative")


def _bundle_hashes(
    exposures: pd.DataFrame,
    factor_returns: pd.DataFrame,
    covariance: pd.DataFrame,
    specific_risk: pd.DataFrame,
    *,
    extra: Mapping[str, str] | None,
) -> dict[str, str]:
    hashes = {
        "exposures": hash_table(exposures),
        "factor_returns": hash_table(factor_returns),
        "factor_covariance": hash_table(covariance),
        "specific_risk": hash_table(specific_risk),
    }
    if extra is None:
        return hashes
    for key, value in extra.items():
        if key in hashes:
            raise SchemaError(f"input hash {key!r} is reserved for a bundle table")
        hashes[key] = value
    return hashes


def _record_parameters(
    parameters: Mapping[str, Any],
    *,
    return_unit: ReturnUnit,
    annualisation_factor: float,
) -> dict[str, Any]:
    merged = dict(parameters)
    merged["return_unit"] = return_unit.value
    merged["annualisation_factor"] = annualisation_factor
    return merged


def _attach_table_record(
    table: pd.DataFrame,
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    as_of: str,
    on_missing: str,
) -> pd.DataFrame:
    record = RunRecord.build(
        table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=as_of,
        contract="table",
        on_missing=on_missing,
    )
    return attach_run_record(table, record)


def _holding_weights(
    holdings: object, *, policy: str, bundle_as_of: date | pd.Timestamp
) -> pd.DataFrame:
    if isinstance(holdings, Positions):
        left, right = require_compatible_as_of(holdings.as_of, bundle_as_of)
        if left != right:
            raise AlignmentError("positions as_of must match the factor-model as_of")
        table = holdings.table
        if "weight" not in table.columns:
            raise SchemaError("positions must include a weight column")
        weights = table.loc[:, ["weight"]].copy()
    elif isinstance(holdings, pd.DataFrame):
        if "weight" not in holdings.columns:
            raise SchemaError("holdings must include a weight column")
        weights = holdings.loc[:, ["weight"]].copy()
        weights.index = holdings.index
        weights.index.name = holdings.index.name or "identifier"
        _validate_plain_weights(weights["weight"])
    else:
        raise SchemaError("holdings must be Positions or a DataFrame with a weight column")
    labels: list[str] = []
    kinds = (
        holdings["identifier_kind"]
        if isinstance(holdings, pd.DataFrame) and ("identifier_kind" in holdings.columns)
        else None
    )
    for offset, identifier in enumerate(weights.index):
        if not isinstance(identifier, str):
            raise IdentifierError("holding index labels must be identifier strings")
        if kinds is not None:
            labels.append(validate_identifier(identifier, str(kinds.iloc[offset])).value)
        else:
            labels.append(identifier.strip().upper())
    if len(labels) != len(set(labels)):
        raise AlignmentError("holding identifiers must be unique")
    weights.index = pd.Index(labels, name="identifier")
    if policy == "raise" and bool(weights["weight"].isna().any()):
        raise MissingDataError("weight")
    return weights


def _validate_plain_weights(series: pd.Series) -> None:
    dtype = str(series.dtype)
    if dtype not in {"float64", "Float64"}:
        raise SchemaError("column 'weight': dtype must be float64")
    for value in series.tolist():
        if _is_missing_weight(value):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
            raise SchemaError("column 'weight': values must be finite decimal weights")
        number = float(cast(float, value))
        if not math.isfinite(number):
            raise SchemaError("column 'weight': values must be finite")
        if abs(number) > _WEIGHT_ABS_LIMIT:
            raise SchemaError(
                "column 'weight': weight must be a decimal fraction, not a percent-scale value"
            )


def _is_missing_weight(value: object) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(missing) if isinstance(missing, (bool, np.bool_)) else False


def _missing_column(weights: pd.Series, exposures: pd.DataFrame, specific: pd.Series) -> str | None:
    if bool(weights.isna().any()):
        return "weight"
    if bool(exposures.isna().any().any()):
        missing = [str(name) for name in exposures.columns if bool(exposures[name].isna().any())]
        return missing[0] if missing else "exposures"
    if bool(specific.isna().any()):
        return "specific_risk"
    return None


def _portfolio_risk(
    *,
    exposures: pd.DataFrame,
    covariance: pd.DataFrame,
    specific_risk: pd.DataFrame,
    weights: pd.DataFrame,
    factors: tuple[str, ...],
    on_missing: str,
) -> _MeasuredRisk:
    holding_ids = [str(label) for label in weights.index]
    model_ids = set(map(str, exposures.index))
    missing_ids = [label for label in holding_ids if label not in model_ids]
    if missing_ids:
        joined = ", ".join(missing_ids)
        raise AlignmentError(f"factor model is missing identifiers: {joined}")
    used_weights = weights["weight"].reindex(holding_ids)
    used_exposures = exposures.reindex(holding_ids).loc[:, list(factors)]
    used_specific = specific_risk["specific_risk"].reindex(holding_ids)
    missing_column = _missing_column(used_weights, used_exposures, used_specific)
    if missing_column is not None:
        if on_missing == "raise":
            raise MissingDataError(missing_column)
        nan = float("nan")
        zeros = tuple(nan for _ in factors)
        return _MeasuredRisk(
            total_variance=nan,
            total_volatility=nan,
            systematic_variance=nan,
            specific_variance=nan,
            systematic_volatility=nan,
            specific_volatility=nan,
            factor_exposure=zeros,
            factor_contribution=zeros,
            missing=True,
        )
    weight_vec = np.asarray(used_weights.to_numpy(dtype=float), dtype=float)
    exposure_matrix = np.asarray(used_exposures.to_numpy(dtype=float), dtype=float)
    specific_vec = np.asarray(used_specific.to_numpy(dtype=float), dtype=float)
    factor_exposure = np.asarray(exposure_matrix.T @ weight_vec, dtype=float)
    cov = np.asarray(
        covariance.loc[list(factors), list(factors)].to_numpy(dtype=float),
        dtype=float,
    )
    systematic = float(factor_exposure.T @ cov @ factor_exposure)
    specific = float(np.sum(np.square(weight_vec * specific_vec)))
    total = systematic + specific
    exposure_norm_sq = float(factor_exposure @ factor_exposure)
    cov_scale = _matrix_scale(cov)
    scale = max(
        cov_scale,
        abs(systematic),
        abs(specific),
        abs(total),
        exposure_norm_sq * cov_scale,
        0.0,
    )
    systematic = _clean_variance(systematic, scale=scale, label="systematic variance")
    specific = _clean_variance(specific, scale=scale, label="specific variance")
    total = _clean_variance(total, scale=scale, label="total variance")
    marginal = np.asarray(cov @ factor_exposure, dtype=float)
    contrib = tuple(float(factor_exposure[i] * marginal[i]) for i in range(len(factors)))
    return _MeasuredRisk(
        total_variance=total,
        total_volatility=math.sqrt(total),
        systematic_variance=systematic,
        specific_variance=specific,
        systematic_volatility=math.sqrt(systematic),
        specific_volatility=math.sqrt(specific),
        factor_exposure=tuple(float(value) for value in factor_exposure),
        factor_contribution=contrib,
        missing=False,
    )


def _clean_variance(value: float, *, scale: float, label: str) -> float:
    if not math.isfinite(value):
        raise SchemaError(f"{label} must be finite")
    if value >= 0.0:
        return value
    tolerance = _VARIANCE_RTOL * scale if scale > 0.0 else 0.0
    if value >= -tolerance:
        return 0.0
    raise SchemaError(f"{label} is negative beyond numerical tolerance")


def _summary_table(measured: _MeasuredRisk, *, return_unit: ReturnUnit) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "systematic_variance": [measured.systematic_variance],
            "specific_variance": [measured.specific_variance],
            "total_variance": [measured.total_variance],
            "systematic_volatility": [measured.systematic_volatility],
            "specific_volatility": [measured.specific_volatility],
            "total_volatility": [measured.total_volatility],
        },
        index=pd.Index(["portfolio"], name="book"),
    )
    variance_unit = _variance_unit(return_unit).value
    vol_unit = _volatility_unit(return_unit).value
    frame.attrs[UNIT_ATTR] = {
        "systematic_variance": variance_unit,
        "specific_variance": variance_unit,
        "total_variance": variance_unit,
        "systematic_volatility": vol_unit,
        "specific_volatility": vol_unit,
        "total_volatility": vol_unit,
    }
    return frame


def _contribution_table(
    measured: _MeasuredRisk, *, factors: tuple[str, ...], return_unit: ReturnUnit
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "factor_exposure": list(measured.factor_exposure),
            "variance_contribution": list(measured.factor_contribution),
        },
        index=pd.Index(list(factors), name="factor"),
    )
    frame.attrs[UNIT_ATTR] = {
        "factor_exposure": Unit.FACTOR_EXPOSURE.value,
        "variance_contribution": _variance_unit(return_unit).value,
    }
    return frame
