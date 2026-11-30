"""Risk model, alpha and transaction cost providers: the protocols data sources implement.

The package defines the protocols only; the package never fetches data. An
adapter maps the provider's ids and units onto FactorRiskModel or
AlphaSignal and is validated like any other model, so a bad model fails at
construction.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Protocol, runtime_checkable

from .alpha import AlphaSignal
from .costs import TransactionCostModel
from .models import FactorRiskModel


@runtime_checkable
class RiskModelProvider(Protocol):
    """Supply a factor risk model for a set of assets at a point in time.

    Implement this protocol to connect the engine to a risk data source. The
    adapter returns declarative data, so data access stays outside the
    package: map the source's asset ids to universe ids (no whitespace or
    brackets), supply exposures, factor covariance and specific variance in one
    consistent unit (state the annualisation), and let FactorRiskModel validate
    the result. It is checked structurally: any object with a matching
    risk_model method is accepted.
    """

    def risk_model(self, asset_ids: Sequence[str], as_of: date) -> FactorRiskModel:
        """Return the risk model covering the assets as of the given date.

        Parameters
        ----------
        asset_ids : sequence of str
            Universe ids to cover; the model may cover more assets.
        as_of : datetime.date
            Observation date of the model.

        Returns
        -------
        FactorRiskModel
            The validated model, with units consistent with the problem.
        """
        ...


@runtime_checkable
class AlphaProvider(Protocol):
    """Supply a per-asset expected-return signal for a set of assets at a date.

    Implement this protocol to connect the engine to an alpha data source. The
    adapter returns a declarative signal: one value (and optional standard
    error) per asset id, in the risk model's horizon and units (an annual
    covariance needs annual alphas). It is checked structurally: any object
    with a matching alpha method is accepted. It never returns callables,
    and the engine never fetches data.
    """

    def alpha(self, asset_ids: Sequence[str], as_of: date) -> AlphaSignal:
        """Return the alpha signal for the assets as of the given date.

        Parameters
        ----------
        asset_ids : sequence of str
            Universe ids to cover; the signal should name exactly these ids.
        as_of : datetime.date
            Observation date of the signal.

        Returns
        -------
        AlphaSignal
            The validated signal, with units consistent with the risk model.
        """
        ...


@runtime_checkable
class TransactionCostProvider(Protocol):
    """Supply a transaction cost model for a set of assets at a date.

    Implement this protocol to connect the engine to a cost data source. The
    adapter returns a declarative model covering exactly the requested ids
    (per_asset entries, or a default), in NAV-fraction units for the portfolio
    the problem describes; the engine never fetches data. It is checked
    structurally: any object with a matching transaction_costs method is
    accepted.
    """

    def transaction_costs(self, asset_ids: Sequence[str], as_of: date) -> TransactionCostModel:
        """Return the transaction cost model for the assets as of the given date.

        Parameters
        ----------
        asset_ids : sequence of str
            Universe ids to cover; the model should name exactly these ids.
        as_of : datetime.date
            Observation date of the model.

        Returns
        -------
        TransactionCostModel
            The validated model, with costs in fractions of NAV.
        """
        ...
