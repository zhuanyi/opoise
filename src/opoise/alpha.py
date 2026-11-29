"""Alpha signal: expected returns per asset with optional uncertainty.

An alpha signal carries the expected return of each asset over the risk model's
horizon, in fractions, with an optional per-asset standard deviation of the
estimate. The engine never estimates alphas; it reads a declarative signal.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_CONFIG = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class AlphaSignal(BaseModel):
    """Per-asset expected returns with optional uncertainty.

    An alpha signal is a declarative input: the engine reads it, never
    estimates it. Units must match the risk model's horizon (an annual
    covariance needs annual alphas), in fractions (0.02 = 2%).

    Attributes
    ----------
    values : dict of str to float
        Expected return per asset id, in the risk model's horizon and units.
        May be empty with missing="zero" (an all-zero signal).
    uncertainty : dict of str to float or None
        Standard deviation of each alpha estimate, same units as values,
        non-negative. When given, must have exactly the keys of values: an
        asset without an alpha cannot have an uncertainty, and an alpha
        without an uncertainty is refused rather than silently given zero.
        Excluded from dumps when None.
    missing : {"error", "zero"}
        How to treat universe assets absent from values: "error" refuses them,
        "zero" treats them as zero. Default "error".

    Raises
    ------
    pydantic.ValidationError
        If a value is not finite ("Input should be a finite number"), if a
        value is None ("Input should be a valid number"), if an uncertainty
        key is not in values ("alpha: uncertainty for asset '<id>' has no
        alpha"), if an uncertainty is negative ("alpha: uncertainty of '<id>'
        is negative"), if an uncertainty is missing for an asset in values
        ("alpha: uncertainty missing for assets: ..."), if an extra key is
        given ("Extra inputs are not permitted"), or if missing is not one of
        the two names ("Input should be 'error' or 'zero'").

    Examples
    --------
    >>> from opoise import AlphaSignal
    >>> sig = AlphaSignal(values={"A000": 0.02, "A001": 0.01},
    ...                   uncertainty={"A000": 0.005, "A001": 0.004})
    >>> sig.values["A000"]
    0.02
    """

    model_config = _CONFIG

    values: dict[str, float]
    uncertainty: dict[str, float] | None = Field(default=None, exclude_if=lambda value: value is None)
    missing: Literal["error", "zero"] = "error"

    @model_validator(mode="after")
    def _check(self) -> AlphaSignal:
        if self.uncertainty is not None:
            for asset_id in self.uncertainty:
                if asset_id not in self.values:
                    raise ValueError(f"alpha: uncertainty for asset '{asset_id}' has no alpha")
            for asset_id, value in self.uncertainty.items():
                if value < 0:
                    raise ValueError(f"alpha: uncertainty of '{asset_id}' is negative")
            missing_unc = [asset_id for asset_id in self.values if asset_id not in self.uncertainty]
            if missing_unc:
                message = f"alpha: uncertainty missing for assets: {', '.join(missing_unc[:5])}"
                if len(missing_unc) > 5:
                    message += f" (+{len(missing_unc) - 5} more)"
                raise ValueError(message)
        return self
