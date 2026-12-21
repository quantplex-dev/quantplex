"""Frozen factor-model bundle with explicit units and annualisation.

A :class:`FactorModelBundle` holds exposures, factor returns, factor
covariance, and specific risk. Construction copies each table, checks
alignment, and rejects an asymmetric or non-positive-semi-definite
covariance. Return unit and the covariance annualisation factor are
declared on the bundle. Conversions are explicit methods. Mixing units or
horizons raises.

:meth:`FactorModelBundle.total_risk` and
:meth:`FactorModelBundle.decompose` report variance and volatility. They
do not choose holdings.
"""

from __future__ import annotations

import math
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
    verify_run_record,
)
from quantplex.risk.schema.tables import (
    ColumnSpec,
    TableSpec,
    Unit,
    check_on_missing,
    copy_frame,
    normalize_as_of,
)

_SYMMETRY_ATOL = 1e-12
_PSD_RTOL = 1e-10
_UNIT_ATTR = "quantplex_units"
_PERCENT_PER_DECIMAL = 100.0


class ReturnUnit(StrEnum):
    """Return unit declared by a factor-model bundle.

    ``DECIMAL`` stores a return of one percent as ``0.01``. ``PERCENT``
    stores the same return as ``1.0``. The two units are never mixed.
    """

    DECIMAL = "decimal"
    PERCENT = "percent"


SPECIFIC_RISK_SPEC = TableSpec(
    name="specific_risk",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("specific_risk", "float64", False, Unit.VOLATILITY),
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


def factor_covariance_spec(factors: Sequence[str]) -> TableSpec:
    """Return the factor-covariance contract for ``factors``."""
    names = _factor_names(factors)
    return TableSpec(
        name="factor_covariance",
        columns=tuple(ColumnSpec(name, "float64", False, Unit.VARIANCE) for name in names),
        index_unique=True,
        index_timezone=None,
        index_name="factor",
    )


@dataclass(frozen=True, eq=False)
class FactorRiskReport:
    """Read-only factor-risk measurement.

    ``summary`` carries the variance and volatility totals. ``contributions``
    is present on a decomposition and holds one row per factor. Both tables
    carry a :class:`RunRecord`.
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
        """Defensive copy of per-factor contributions, or ``None``."""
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
    Accessors return fresh copies.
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
            Specific volatility indexed by identifier.
        as_of :
            :class:`datetime.date` or timezone-aware timestamp.
        return_unit :
            ``decimal`` or ``percent``.
        annualisation_factor :
            Periods per year of the stored covariance. ``1`` means the
            covariance is already annualised. ``252`` means the covariance
            is a one-period matrix with 252 periods in a year.
        timestamp :
            Caller-supplied timezone-aware UTC timestamp for the run record.
        parameters :
            Must include ``conventions`` and ``seed``.
        input_hashes :
            Optional input checksums.
        on_missing :
            Policy used by aggregations. ``raise`` or ``propagate``.
        """
        policy = check_on_missing(on_missing)
        as_of_value = normalize_as_of(as_of)
        unit = parse_return_unit(return_unit)
        factor = parse_annualisation_factor(annualisation_factor)
        names = _covariance_factors(factor_covariance)
        frozen_cov = factor_covariance_spec(names).validate(factor_covariance, on_missing=policy)
        frozen_exp = exposures_spec(names).validate(exposures, on_missing=policy)
        frozen_ret = factor_returns_spec(names, return_unit=unit).validate(
            factor_returns, on_missing=policy
        )
        frozen_spec = SPECIFIC_RISK_SPEC.validate(specific_risk, on_missing=policy)
        _stamp_units(frozen_cov, factor_covariance_spec(names))
        _stamp_units(frozen_exp, exposures_spec(names))
        _stamp_units(frozen_ret, factor_returns_spec(names, return_unit=unit))
        _stamp_units(frozen_spec, SPECIFIC_RISK_SPEC)
        _validate_identifiers(frozen_exp, table_name="exposures")
        _validate_identifiers(frozen_spec, table_name="specific_risk")
        _validate_alignment(frozen_exp, frozen_ret, frozen_cov, frozen_spec, names)
        _validate_covariance(frozen_cov, names)
        _validate_specific_risk(frozen_spec)
        hashes = _bundle_hashes(
            frozen_exp,
            frozen_ret,
            frozen_cov,
            frozen_spec,
            extra=input_hashes,
        )
        record = RunRecord.build(
            frozen_exp,
            timestamp=timestamp,
            parameters=parameters,
            input_hashes=hashes,
        )
        return cls(
            _as_of=as_of_value,
            _exposures=attach_run_record(frozen_exp, record),
            _factor_returns=_attach_table_record(
                frozen_ret, timestamp=timestamp, parameters=parameters, input_hashes=hashes
            ),
            _factor_covariance=_attach_table_record(
                frozen_cov, timestamp=timestamp, parameters=parameters, input_hashes=hashes
            ),
            _specific_risk=_attach_table_record(
                frozen_spec, timestamp=timestamp, parameters=parameters, input_hashes=hashes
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
        """Defensive copy of the specific-risk table."""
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
        """Declared covariance annualisation factor."""
        return self._annualisation_factor

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`exposures`."""
        return self._run

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy used by aggregations."""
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
        _validate_covariance(self._factor_covariance, names)
        _validate_specific_risk(self._specific_risk)
        _check_declared_units(
            self._factor_returns,
            factor_returns_spec(names, return_unit=self._return_unit),
        )
        _check_declared_units(self._factor_covariance, factor_covariance_spec(names))
        _check_declared_units(self._exposures, exposures_spec(names))
        _check_declared_units(self._specific_risk, SPECIFIC_RISK_SPEC)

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
        if not math.isclose(factor, self._annualisation_factor, rel_tol=0.0, abs_tol=0.0):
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
        returns.attrs.pop(_UNIT_ATTR, None)
        covariance.attrs.pop(_UNIT_ATTR, None)
        specific.attrs.pop(_UNIT_ATTR, None)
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
        covariance.attrs.pop(_UNIT_ATTR, None)
        specific.attrs.pop(_UNIT_ATTR, None)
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

        Factor contributions sum to systematic variance. Systematic plus
        specific variance equals total variance. This method reports. It
        does not choose holdings.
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
        self.validate()
        self.require_conventions(
            return_unit=return_unit,
            annualisation_factor=annualisation_factor,
        )
        policy = self._on_missing if on_missing is None else check_on_missing(on_missing)
        weights = _holding_weights(holdings, policy=policy)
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
        record = RunRecord.build(
            summary,
            timestamp=timestamp,
            parameters=parameters,
            input_hashes=hashes,
        )
        attached_summary = attach_run_record(summary, record)
        attached_contributions: pd.DataFrame | None = None
        if contributions:
            contrib = _contribution_table(measured, factors=self._factors)
            contrib_record = RunRecord.build(
                contrib,
                timestamp=timestamp,
                parameters=parameters,
                input_hashes=hashes,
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
    """Return ``value`` as a positive finite annualisation factor."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnnualisationError("annualisation factor must be a positive finite number")
    factor = float(value)
    if not math.isfinite(factor) or factor <= 0.0:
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
    frame.attrs[_UNIT_ATTR] = {
        column.name: column.unit.value if isinstance(column.unit, Unit) else str(column.unit)
        for column in spec.columns
    }


def _check_declared_units(frame: pd.DataFrame, spec: TableSpec) -> None:
    declared = frame.attrs.get(_UNIT_ATTR)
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


def _validate_identifiers(table: pd.DataFrame, *, table_name: str) -> None:
    for identifier, kind in zip(table.index, table["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError(f"{table_name} index labels must be identifier strings")
        try:
            scheme = IdentifierKind(str(kind))
        except ValueError as exc:
            raise IdentifierError(f"unknown identifier kind {kind!r}") from exc
        validate_identifier(identifier, scheme)


def _validate_alignment(
    exposures: pd.DataFrame,
    factor_returns: pd.DataFrame,
    covariance: pd.DataFrame,
    specific_risk: pd.DataFrame,
    factors: tuple[str, ...],
) -> None:
    exposure_ids = tuple(str(label) for label in exposures.index)
    specific_ids = tuple(str(label) for label in specific_risk.index)
    if set(exposure_ids) != set(specific_ids):
        raise AlignmentError("exposures and specific risk must share the same identifiers")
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


def _validate_covariance(covariance: pd.DataFrame, factors: tuple[str, ...]) -> None:
    matrix = np.asarray(
        covariance.loc[list(factors), list(factors)].to_numpy(dtype=float),
        dtype=float,
    )
    if matrix.shape != (len(factors), len(factors)):
        raise CovarianceError("factor covariance must be square")
    if not np.isfinite(matrix).all():
        raise CovarianceError("factor covariance must be finite")
    asymmetry = float(np.max(np.abs(matrix - matrix.T)))
    if asymmetry > _SYMMETRY_ATOL:
        raise CovarianceError("factor covariance must be symmetric")
    eigenvalues = np.asarray(np.linalg.eigvalsh(matrix), dtype=float)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if float(np.min(eigenvalues)) < -_PSD_RTOL * scale:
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


def _attach_table_record(
    table: pd.DataFrame,
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
) -> pd.DataFrame:
    record = RunRecord.build(
        table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
    )
    return attach_run_record(table, record)


def _holding_weights(holdings: object, *, policy: str) -> pd.DataFrame:
    if isinstance(holdings, Positions):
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
    else:
        raise SchemaError("holdings must be Positions or a DataFrame with a weight column")
    if weights.index.name != "identifier":
        weights.index.name = "identifier"
    if not bool(weights.index.is_unique):
        raise AlignmentError("holding identifiers must be unique")
    if policy == "raise" and bool(weights["weight"].isna().any()):
        raise MissingDataError("weight")
    return weights


def _portfolio_risk(
    *,
    exposures: pd.DataFrame,
    covariance: pd.DataFrame,
    specific_risk: pd.DataFrame,
    weights: pd.DataFrame,
    factors: tuple[str, ...],
    on_missing: str,
) -> _MeasuredRisk:
    missing_ids = [str(label) for label in weights.index if label not in exposures.index]
    if missing_ids:
        joined = ", ".join(missing_ids)
        raise AlignmentError(f"factor model is missing identifiers: {joined}")
    aligned_weights = weights["weight"].reindex(exposures.index)
    holding_mask = exposures.index.isin(weights.index)
    used_weights = aligned_weights.loc[holding_mask]
    used_exposures = exposures.loc[holding_mask, list(factors)]
    used_specific = specific_risk.loc[holding_mask, "specific_risk"]
    missing = bool(
        used_weights.isna().any() or used_exposures.isna().any().any() or used_specific.isna().any()
    )
    if missing:
        if on_missing == "raise":
            raise MissingDataError("weight")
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
    marginal = np.asarray(cov @ factor_exposure, dtype=float)
    contrib = tuple(float(factor_exposure[i] * marginal[i]) for i in range(len(factors)))
    return _MeasuredRisk(
        total_variance=total,
        total_volatility=math.sqrt(total) if total >= 0.0 else float("nan"),
        systematic_variance=systematic,
        specific_variance=specific,
        systematic_volatility=math.sqrt(systematic) if systematic >= 0.0 else float("nan"),
        specific_volatility=math.sqrt(specific) if specific >= 0.0 else float("nan"),
        factor_exposure=tuple(float(value) for value in factor_exposure),
        factor_contribution=contrib,
        missing=False,
    )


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
    variance_unit = Unit.VARIANCE.value if return_unit is ReturnUnit.DECIMAL else "percent_variance"
    vol_unit = Unit.VOLATILITY.value if return_unit is ReturnUnit.DECIMAL else "percent_volatility"
    frame.attrs[_UNIT_ATTR] = {
        "systematic_variance": variance_unit,
        "specific_variance": variance_unit,
        "total_variance": variance_unit,
        "systematic_volatility": vol_unit,
        "specific_volatility": vol_unit,
        "total_volatility": vol_unit,
    }
    return frame


def _contribution_table(measured: _MeasuredRisk, *, factors: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "factor_exposure": list(measured.factor_exposure),
            "variance_contribution": list(measured.factor_contribution),
        },
        index=pd.Index(list(factors), name="factor"),
    )
    frame.attrs[_UNIT_ATTR] = {
        "factor_exposure": Unit.FACTOR_EXPOSURE.value,
        "variance_contribution": Unit.VARIANCE.value,
    }
    return frame
