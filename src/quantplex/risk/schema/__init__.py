"""Tabular contracts for the read-only risk framework.

Positions, ETF constituents, factor-model bundles, identifier labels,
table specs, and run records live here. Importing the subpackage requires
the ``risk`` extra.

``import quantplex`` and ``import quantplex.risk`` stay dependency-free.
Identifier master data is the caller's licensing responsibility. This
package validates labels only.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.schema")

from quantplex.risk.schema.constituents import CONSTITUENTS_SPEC as CONSTITUENTS_SPEC
from quantplex.risk.schema.constituents import Constituents as Constituents
from quantplex.risk.schema.errors import AlignmentError as AlignmentError
from quantplex.risk.schema.errors import AnnualisationError as AnnualisationError
from quantplex.risk.schema.errors import AsOfError as AsOfError
from quantplex.risk.schema.errors import CheckDigitError as CheckDigitError
from quantplex.risk.schema.errors import ColumnError as ColumnError
from quantplex.risk.schema.errors import CovarianceError as CovarianceError
from quantplex.risk.schema.errors import DtypeError as DtypeError
from quantplex.risk.schema.errors import DuplicateIndexError as DuplicateIndexError
from quantplex.risk.schema.errors import IdentifierError as IdentifierError
from quantplex.risk.schema.errors import IndexConstraintError as IndexConstraintError
from quantplex.risk.schema.errors import IndexTimezoneError as IndexTimezoneError
from quantplex.risk.schema.errors import MissingColumnError as MissingColumnError
from quantplex.risk.schema.errors import MissingDataError as MissingDataError
from quantplex.risk.schema.errors import MixedTimezoneError as MixedTimezoneError
from quantplex.risk.schema.errors import NaiveTimestampError as NaiveTimestampError
from quantplex.risk.schema.errors import NullabilityError as NullabilityError
from quantplex.risk.schema.errors import ProvenanceError as ProvenanceError
from quantplex.risk.schema.errors import ReturnUnitError as ReturnUnitError
from quantplex.risk.schema.errors import SchemaError as SchemaError
from quantplex.risk.schema.errors import StaleRunRecordError as StaleRunRecordError
from quantplex.risk.schema.errors import TimezoneError as TimezoneError
from quantplex.risk.schema.errors import UnexpectedColumnError as UnexpectedColumnError
from quantplex.risk.schema.errors import UnitError as UnitError
from quantplex.risk.schema.factors import SPECIFIC_RISK_SPEC as SPECIFIC_RISK_SPEC
from quantplex.risk.schema.factors import FactorModelBundle as FactorModelBundle
from quantplex.risk.schema.factors import FactorRiskReport as FactorRiskReport
from quantplex.risk.schema.factors import ReturnUnit as ReturnUnit
from quantplex.risk.schema.factors import exposures_spec as exposures_spec
from quantplex.risk.schema.factors import factor_covariance_spec as factor_covariance_spec
from quantplex.risk.schema.factors import factor_returns_spec as factor_returns_spec
from quantplex.risk.schema.factors import parse_annualisation_factor as parse_annualisation_factor
from quantplex.risk.schema.factors import parse_return_unit as parse_return_unit
from quantplex.risk.schema.factors import specific_risk_spec as specific_risk_spec
from quantplex.risk.schema.ids import Identifier as Identifier
from quantplex.risk.schema.ids import IdentifierKind as IdentifierKind
from quantplex.risk.schema.ids import validate_identifier as validate_identifier
from quantplex.risk.schema.policy import Policy as Policy
from quantplex.risk.schema.policy import PolicyError as PolicyError
from quantplex.risk.schema.policy import PolicyLimit as PolicyLimit
from quantplex.risk.schema.policy import load_policy_schema as load_policy_schema
from quantplex.risk.schema.policy import parse_policy as parse_policy
from quantplex.risk.schema.policy import policy_checksum as policy_checksum
from quantplex.risk.schema.positions import POSITIONS_SPEC as POSITIONS_SPEC
from quantplex.risk.schema.positions import Positions as Positions
from quantplex.risk.schema.provenance import RUN_RECORD_ATTR as RUN_RECORD_ATTR
from quantplex.risk.schema.provenance import RunRecord as RunRecord
from quantplex.risk.schema.provenance import attach_run_record as attach_run_record
from quantplex.risk.schema.provenance import hash_table as hash_table
from quantplex.risk.schema.provenance import verify_policy_checksum as verify_policy_checksum
from quantplex.risk.schema.provenance import verify_run_record as verify_run_record
from quantplex.risk.schema.tables import ColumnSpec as ColumnSpec
from quantplex.risk.schema.tables import TableSpec as TableSpec
from quantplex.risk.schema.tables import Unit as Unit
from quantplex.risk.schema.tables import check_on_missing as check_on_missing
from quantplex.risk.schema.tables import column_sum as column_sum
from quantplex.risk.schema.tables import list_from_series as list_from_series
from quantplex.risk.schema.tables import normalize_as_of as normalize_as_of
from quantplex.risk.schema.tables import require_compatible_as_of as require_compatible_as_of
from quantplex.risk.schema.tables import require_utc_timestamp as require_utc_timestamp
from quantplex.risk.schema.tables import series_from_list as series_from_list

__all__ = [
    "CONSTITUENTS_SPEC",
    "POSITIONS_SPEC",
    "RUN_RECORD_ATTR",
    "SPECIFIC_RISK_SPEC",
    "AlignmentError",
    "AnnualisationError",
    "AsOfError",
    "CheckDigitError",
    "ColumnError",
    "ColumnSpec",
    "Constituents",
    "CovarianceError",
    "DtypeError",
    "DuplicateIndexError",
    "FactorModelBundle",
    "FactorRiskReport",
    "Identifier",
    "IdentifierError",
    "IdentifierKind",
    "IndexConstraintError",
    "IndexTimezoneError",
    "MissingColumnError",
    "MissingDataError",
    "MixedTimezoneError",
    "NaiveTimestampError",
    "NullabilityError",
    "Policy",
    "PolicyError",
    "PolicyLimit",
    "Positions",
    "ProvenanceError",
    "ReturnUnit",
    "ReturnUnitError",
    "RunRecord",
    "SchemaError",
    "StaleRunRecordError",
    "TableSpec",
    "TimezoneError",
    "UnexpectedColumnError",
    "Unit",
    "UnitError",
    "attach_run_record",
    "check_on_missing",
    "column_sum",
    "exposures_spec",
    "factor_covariance_spec",
    "factor_returns_spec",
    "hash_table",
    "list_from_series",
    "load_policy_schema",
    "normalize_as_of",
    "parse_annualisation_factor",
    "parse_policy",
    "parse_return_unit",
    "policy_checksum",
    "require_compatible_as_of",
    "require_utc_timestamp",
    "series_from_list",
    "specific_risk_spec",
    "validate_identifier",
    "verify_policy_checksum",
    "verify_run_record",
]
