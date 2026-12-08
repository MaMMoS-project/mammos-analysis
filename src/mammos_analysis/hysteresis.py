"""Hysteresis analysis and postprocessing functions."""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING

import mammos_entity as me
import mammos_units as u
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    import mammos_entity
    import mammos_units
    import matplotlib
    import numpy


class ExtrinsicProperties(me.EntityCollection):
    """Extrinsic properties extracted from a hysteresis loop."""

    def __init__(
        self,
        Hc: mammos_entity.Entity,
        Mr: mammos_entity.Entity,
        BHmax: mammos_entity.Entity,
        description: str = "",
    ) -> None:
        """Create a new ExtrinsicProperties collection.

        Args:
            Hc: :entity:`CoercivityHcExternal`.
            Mr: :entity:`Remanence`.
            BHmax: :entity:`MaximumEnergyProduct`.
            description: Description of the collection.
        """
        me._entity.ensure_entity("CoercivityHcExternal", Hc=Hc)
        me._entity.ensure_entity("Remanence", Mr=Mr)
        me._entity.ensure_entity("MaximumEnergyProduct", BHmax=BHmax)
        super().__init__(description=description, Hc=Hc, Mr=Mr, BHmax=BHmax)


class MaximumEnergyProductProperties(me.EntityCollection):
    """Properties related to the maximum energy product in a hysteresis loop."""

    def __init__(
        self,
        Hd: mammos_entity.Entity,
        Bd: mammos_entity.Entity,
        BHmax: mammos_entity.Entity,
        description: str = "",
    ) -> None:
        """Create a new MaximumEnergyProductProperties collection.

        Args:
            Hd: :entity:`ExternalMagneticField` at which BHmax occurs.
            Bd: :entity:`MagneticFluxDensity` at which BHmax occurs.
            BHmax: :entity:`MaximumEnergyProduct`.
            description: Description of the collection.
        """
        me._entity.ensure_entity("ExternalMagneticField", Hd=Hd)
        me._entity.ensure_entity("MagneticFluxDensity", Bd=Bd)
        me._entity.ensure_entity("MaximumEnergyProduct", BHmax=BHmax)
        super().__init__(description=description, Hd=Hd, Bd=Bd, BHmax=BHmax)


class LinearSegmentProperties(me.EntityCollection):
    """Linear segment properties extracted from a hysteresis loop."""

    def __init__(
        self,
        Mr: mammos_entity.Entity,
        Hmax: mammos_entity.Entity,
        gradient: mammos_units.Quantity,
        _H: mammos_entity.Entity | None = None,
        _M: mammos_entity.Entity | None = None,
        description: str = "",
    ) -> None:
        """Create a new LinearSegmentProperties collection.

        Args:
            Mr: :entity:`Remanence` — M(H=0) from the linear segment fit.
            Hmax: :entity:`ExternalMagneticField` — largest field value in the linear
                segment.
            gradient: Slope of the linear fit (dimensionless).
            _H: Original :entity:`ExternalMagneticField` data (used for plotting).
            _M: Original :entity:`Magnetization` data (used for plotting).
            description: Description of the collection.
        """
        me._entity.ensure_entity("Remanence", Mr=Mr)
        me._entity.ensure_entity("ExternalMagneticField", Hmax=Hmax)
        if not isinstance(gradient, u.Quantity):
            raise TypeError(f"Argument gradient: expected astropy.units.Quantity, got {type(gradient).__name__}.")
        super().__init__(description=description, Mr=Mr, Hmax=Hmax, gradient=gradient)

        if _H is not None:
            me._entity.ensure_entity("ExternalMagneticField", _H=_H)
            self["_H"] = _H

        if _M is not None:
            me._entity.ensure_entity("Magnetization", _M=_M)
            self["_M"] = _M

    def plot(self, ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
        """Plot the magnetization data-points."""
        if not ax:
            _, ax = plt.subplots()
        if "_H" in self and "_M" in self:
            ax.scatter(self._H.q, y=self._M.q, label="Data")
        ax.axvline(self.Hmax.value, color="k", linestyle="--", label="Hmax")

        x = np.linspace(0, self.Hmax.value, 100)
        y = self.gradient.value * x + self.Mr.value
        plt.plot(x, y, linestyle="--", c="r", label="Linear fit")
        plt.legend()
        if "_H" in self and "_M" in self:
            ax.set_xlabel(self._H.axis_label)
            ax.set_ylabel(self._M.axis_label)
        return ax


def _check_monotonicity(arr: numpy.ndarray, direction=None) -> None:
    """Check if an array is monotonically increasing or decreasing.

    Args:
        arr: Input 1D numpy array.
        direction: "increasing", "decreasing", or None for either.

    Raises:
        ValueError: If array contains NaNs or is not monotonic.
    """
    # Check for NaN values
    if np.isnan(arr).any():
        raise ValueError("Array contains NaN values.")

    # Arrays with 0 or 1 elements are considered monotonic
    if arr.size <= 1:
        return

    # Check if array is monotonically increasing or decreasing
    if direction == "increasing":
        if not np.all(np.diff(arr) >= 0):
            raise ValueError("Array is not monotonically increasing.")
    elif direction == "decreasing":
        if not np.all(np.diff(arr) <= 0):
            raise ValueError("Array is not monotonically decreasing.")
    else:
        if not (np.all(np.diff(arr) >= 0) or np.all(np.diff(arr) <= 0)):
            raise ValueError("Array is not monotonic.")


def extract_coercive_field(
    H: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    M: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
) -> mammos_entity.Entity:
    """Extract the coercive field from a hysteresis loop.

    Args:
        H: :entity:`ExternalMagneticField`.
            If no unit is provided, values are interpreted as 'A / m'.
        M: :entity:`Magnetization`.
            If no unit is provided, values are interpreted as 'A / m'.

    Returns:
        :entity:`CoercivityHcExternal` in the same format as H.

    Raises:
        ValueError: If the coercive field cannot be calculated.
    """
    # Extract values for computation
    H = me._entity.from_compatible("ExternalMagneticField", "A / m", H=H, enforce_unit=True)
    M = me._entity.from_compatible(
        "Magnetization",
        "A / m",
        compatible_entities=("SpontaneousMagnetization",),
        M=M,
        enforce_unit=True,
    )

    # Check monotonicity on the values
    _check_monotonicity(H.value)

    if np.isnan(M.q).any() or np.all(M.q == 0):
        return me.Entity("CoercivityHcExternal", np.nan)

    # Interpolation only works on increasing data
    idx = np.argsort(M.q)
    h_sorted = H.q[idx]
    m_sorted = M.q[idx]

    hc_val = abs(
        np.interp(
            0.0,
            m_sorted,
            h_sorted,
            left=np.nan,
            right=np.nan,
        )
    )

    # Check if coercive field is valid
    if np.isnan(hc_val):
        raise ValueError("Failed to calculate coercive field.")

    return me.Entity("CoercivityHcExternal", hc_val)


def extract_remanent_magnetization(
    H: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    M: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
) -> mammos_entity.Entity:
    """Extract the remanent magnetization from a hysteresis loop.

    Args:
        H: :entity:`ExternalMagneticField`.
            If no unit is provided, values are interpreted as 'A / m'.
        M: :entity:`Magnetization`.
            If no unit is provided, values are interpreted as 'A / m'.

    Returns:
        :entity:`Remanence` in the same format as M.

    Raises:
        ValueError: If the field does not cross zero or calculation fails.
    """
    # Determine input types
    H = me._entity.from_compatible("ExternalMagneticField", "A / m", H=H, enforce_unit=True)
    M = me._entity.from_compatible(
        "Magnetization",
        "A / m",
        compatible_entities=("SpontaneousMagnetization",),
        M=M,
        enforce_unit=True,
    )

    # Check monotonicity on the values
    _check_monotonicity(H.value)

    if np.isnan(M.q).any():
        raise ValueError("Magnetization contains NaN values.")

    # Check if field crosses zero axis
    if not ((H.q.min() <= 0) and (H.q.max() >= 0)):
        raise ValueError("Field does not cross zero axis. Cannot calculate remanent magnetization.")

    # Interpolation only works on increasing data
    idx = np.argsort(H.q)
    h_sorted = H.q[idx]
    m_sorted = M.q[idx]

    mr_val = abs(
        np.interp(
            0.0,
            h_sorted,
            m_sorted,
            left=np.nan,
            right=np.nan,
        )
    )

    # Check if remanent magnetization is valid
    if np.isnan(mr_val):
        raise ValueError("Failed to calculate remanent magnetization.")

    # Return in the same type as input
    return me.Entity("Remanence", mr_val)


def extract_B_curve(
    H: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    M: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    demagnetization_coefficient: float,
) -> mammos_entity.Entity:
    r"""Compute the B–H curve from a hysteresis loop.

    The internal field and flux density are computed as
    :math:`H_{int} = H - N_{dem} M` and
    :math:`B_{int} = \mu_0 (H_{int} + M)`, where :math:`N_{dem}` is the
    demagnetizing factor.

    Args:
        H: :entity:`ExternalMagneticField`.
            If no unit is provided, values are interpreted as 'A / m'.
        M: :entity:`Magnetization`.
            If no unit is provided, values are interpreted as 'A / m'.
        demagnetization_coefficient: Demagnetizing factor (0 to 1).

    Returns:
        :entity:`MagneticFluxDensity`.

    Raises:
        ValueError: If the coefficient is out of range.

    Examples:
        >>> import mammos_analysis.hysteresis
        >>> import mammos_entity as me
        >>> H = me.Entity("ExternalMagneticField", [0, 1e4, 2e4], unit="A/m")
        >>> M = me.Entity("Magnetization", [1e5, 2e5, 3e5], unit="A/m")
        >>> mammos_analysis.hysteresis.extract_B_curve(H, M, 1/3)
        Entity(ontology_label='MagneticFluxDensity', ...)

    """
    # TODO the doctest should use the following line but that sometimes
    # fails on Mac and/or Windows
    # MagneticFluxDensity(value=..., unit=T)
    if isinstance(demagnetization_coefficient, int | float):
        if demagnetization_coefficient < 0 or demagnetization_coefficient > 1:
            raise ValueError("Demagnetizing factor must be between 0 and 1.")
    else:
        raise ValueError("Demagnetizing factor must be a float or int.")

    H = me._entity.from_compatible("ExternalMagneticField", "A / m", H=H, enforce_unit=True)
    M = me._entity.from_compatible(
        "Magnetization",
        "A / m",
        compatible_entities=("SpontaneousMagnetization",),
        M=M,
        enforce_unit=True,
    )

    # Calculate internal field and flux density
    H_internal = H.q - demagnetization_coefficient * M.q
    B_internal = (H_internal + M.q) * u.constants.mu0

    return me.Entity("MagneticFluxDensity", value=B_internal)


def extract_BHmax(
    H: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    M: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    demagnetization_coefficient: float,
) -> mammos_entity.Entity:
    r"""Determine the maximum energy product from a hysteresis loop.

    Computes internal fields H_int and B_int from H and M using the
    demagnetizing factor. H and M provide array data for a
    half-hysteresis loop.

    The internal field and flux density are computed as
    :math:`H_{int} = H - N_{dem} M` and
    :math:`B_{int} = \mu_0 (H_{int} + M)`, where :math:`N_{dem}` is the
    demagnetizing factor.

    Args:
        H: :entity:`ExternalMagneticField`.
            If no unit is provided, values are interpreted as 'A / m'.
        M: :entity:`Magnetization`.
            If no unit is provided, values are interpreted as 'A / m'.
        demagnetization_coefficient: Demagnetizing factor (0 to 1).

    Returns:
        :entity:`MaximumEnergyProduct`.

    Raises:
        ValueError: If inputs H and M are not monotonic or there are no
            data points in the second quadrant.

        ValueError: If inputs H and M have different lengths.

        ValueError: If one of H or M is increasing and other is decreasing.

    Warns:
        UserWarning: warns if there are 3 or fewer data points in the
            selected second or fourth quadrant based on which B*Hmax is computed.
            (User feedback on this is welcome - is 3 a good number?)

    """
    H = me._entity.from_compatible("ExternalMagneticField", "A / m", H=H, enforce_unit=True).q
    M = me._entity.from_compatible(
        "Magnetization",
        "A / m",
        compatible_entities=("SpontaneousMagnetization",),
        M=M,
        enforce_unit=True,
    ).q

    if np.all(M == 0):
        return me.Entity("MaximumEnergyProduct", np.nan)

    # processing will not work for full hysteresis loop
    _check_monotonicity(H.value)

    if len(H) != len(M):
        raise ValueError(f"H and M have different lengths {len(H)} and {len(M)} respectively.")

    # check if H is increasing or decreasing
    if np.all((np.diff(H) >= 0) & (np.diff(M) >= 0)):
        # H is increasing
        H = H
        M = M
    elif np.all((np.diff(H) <= 0) & (np.diff(M) <= 0)):
        # H is decreasing
        H = H[::-1]
        M = M[::-1]
    else:
        raise ValueError("H and M should both be either increasing or decreasing.")

    # Calculate internal field and flux density
    H_internal = H - demagnetization_coefficient * M
    B_internal = (H_internal + M) * u.constants.mu0

    if not np.any((H_internal < 0) & (B_internal > 0)):
        if not np.any((H_internal > 0) & (B_internal < 0)):
            raise ValueError(
                "Did not find any values in second or fourth quadrant: ",
                f"{H_internal=}",
                f"{B_internal=}",
                f"{H=}",
                f"{M=}",
            )
        else:
            # flip is from 4th quadrant to 1st quadrant
            # we consider the symmetric hysteresis
            H_internal = -H_internal
            B_internal = -B_internal

    BHmax = _evaluate_interpolated_BHmax(H_internal, B_internal)
    return me.Entity("MaximumEnergyProduct", BHmax, "J/m3")


def _evaluate_interpolated_BHmax(H_internal: np.ndarray, B_internal: np.ndarray) -> numbers.Real:
    """Estimate BHmax via linear interpolation.

    This function estimates BHmax in the second quadrant. At least one data point must be present in this quadrant.

    The second quadrant is split into piecewise linear segments and in each segment the point maximizing the area under
    the plot `H_internal`-`B_internal` is evaluated analytically. Given the slope and the y-intercept of any linear
    segment, we have a formula defining the point on the x-axis maximizing the area in the second quadrant under the
    slope (see :py:func:`_get_area_under_line`). If this maximizing x point is outside of the segment considered,
    we take the maximum possible area inside the segment. Then, the maximum area across all segments is taken.

    This function is not called by the user directly. It is called by :py:func:`hysteresis.extract_BHmax`.

    Args:
        H_internal: H array of the saturation B-H curve.
        B_internal: B array of the saturation B-H curve.

    Returns:
        Estimated Maximum energy product.

    """
    sorting_idx = np.argsort(H_internal)
    h_sorted = H_internal[sorting_idx]
    b_sorted = B_internal[sorting_idx]
    idx_left = np.argmax(b_sorted > 0) - 1  # index in third quadrant closest to second quadrant
    idx_right = np.argmax(h_sorted > 0)  # index in first quadrant closest to second quadrant
    max_list = []
    for idx in range(idx_left, idx_right):
        m = (b_sorted[idx + 1] - b_sorted[idx]) / (h_sorted[idx + 1] - h_sorted[idx])
        q = b_sorted[idx] - m * h_sorted[idx]
        maximizer = h_sorted[idx] if m == 0 else -0.5 * q / m
        if maximizer < h_sorted[idx]:
            max_list.append(_get_area_under_line(h_sorted[idx], m, q))
        elif maximizer > h_sorted[idx + 1]:
            max_list.append(_get_area_under_line(h_sorted[idx + 1], m, q))
        else:
            max_list.append(_get_area_under_line(maximizer, m, q))
    return max(max_list)


def _get_area_under_line(x: numbers.Real, m: numbers.Real, q: numbers.Real) -> numbers.Real:
    """Evaluate area under a linear segment cutting the second quadrant.

    Args:
        x: independent variable.
        m: line slope.
        q: line y-intercept.

    Returns:
        Area in the second quadrant between the linear segment and the x-axis.
    """
    return -x * (m * x + q)


def extrinsic_properties(
    H: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    M: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    demagnetization_coefficient: float | None = None,
) -> ExtrinsicProperties:
    """Compute extrinsic properties of a hysteresis loop.

    Args:
        H: :entity:`ExternalMagneticField`.
            If no unit is provided, values are interpreted as 'A / m'.
        M: :entity:`Magnetization`.
            If no unit is provided, values are interpreted as 'A / m'.
        demagnetization_coefficient: Demagnetizing factor for BHmax.

    Returns:
        ExtrinsicProperties containing Hc, Mr, and BHmax.

    Raises:
        ValueError: If Hc or Mr calculation fails.
    """
    Hc = extract_coercive_field(H, M)
    Mr = extract_remanent_magnetization(H, M)

    BHmax = (
        me.Entity("MaximumEnergyProduct", np.nan)
        if demagnetization_coefficient is None or np.isnan(Hc.value)
        else extract_BHmax(H, M, demagnetization_coefficient)
    )

    return ExtrinsicProperties(
        Hc=me.Entity("CoercivityHcExternal", Hc),
        Mr=me.Entity("Remanence", Mr),
        BHmax=BHmax,
    )


def find_linear_segment(
    H: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    M: mammos_entity.Entity | mammos_units.Quantity | numpy.typing.ArrayLike,
    margin: mammos_entity.Entity | mammos_units.Quantity | numbers.Number,
    method: str = "maxdev",
    min_points: int = 5,
) -> LinearSegmentProperties:
    r"""Identify the largest field value over which the hysteresis loop is linear.

    There are two possible criteria, selected by the `method` argument:

    1. **Max‐Deviation Criterion** (`method="maxdev"`):
       Require that every data point in the segment satisfies

       .. math::

          \max_{\,i_0 \le i \le i_{\max}}\;\bigl|\,M_i - (m\,H_i + b)\bigr|
          \;\le\; \delta,

       where:

       - :math:`\{(H_i, M_i)\}` are the data points,
       - :math:`m` is the fitted slope,
       - :math:`b` is the fitted intercept (value of :math:`M` at :math:`H=0`),
       - :math:`\delta` is the user‐supplied margin (in the same units as :math:`M`).

       This guarantees **each** point lies within :math:`\pm \delta`.

    2. **RMS Criterion** (`method="rms"`):
       Require that the root‐mean‐square error over the segment satisfies

       .. math::

          \mathrm{RMSE}
          \;=\;
          \sqrt{\frac{1}{n}\sum_{\,i=i_0}^{\,i_{\max}}
          \bigl(M_i - (m\,H_i + b)\bigr)^2}
          \;\le\; \delta,

       where :math:`n = i_{\max} - i_0 + 1`. Occasional points may exceed
       :math:`\delta` provided the overall RMS error remains
       within :math:`\delta`.

    Parameters:
        H: Applied magnetic field values. Must be monotonic.
        M: Magnetization values corresponding to `H`.
        margin: Allowed deviation :math:`\delta`.
        method: Which deviation test to use:
            - `"maxdev"` (default): per‐point maximum deviation,
            - `"rms"`: root‐mean‐square deviation.
        min_points: Minimum number of points required to attempt any fit.

    Returns:
        An object containing

        - `Mr`: fitted intercept :math:`b` (magnetization at :math:`H=0`),
        - `Hmax`: largest field value up to which data remain “linear” under the
          chosen criterion,
        - `gradient`: fitted slope :math:`m` (dimensionless).

    Notes:
        **Growing‐Window Fit**
        We attempt to extend the segment one index at a time:

        .. math::

            \{\,i_0,\,i_0+1,\,\dots,\,i\,\}.

        For each candidate endpoint :math:`i`, we fit a line
        :math:`\hat{M}(H) = m\,H + b` via `np.polyfit(H[i_0:i+1], M[i_0:i+1], 1)`.
        Then we compute either:

        - **Max‐Deviation**:
        :math:`\max_{j=i_0}^i\,\bigl|M_j - (m\,H_j + b)\bigr| \le \delta,` or
        - **RMS**:

        .. math::

            \mathrm{RMSE} \;=\;
            \sqrt{\frac{1}{\,i - i_0 + 1\,}
            \sum_{j=i_0}^{i}
            \bigl(M_j - (m\,H_j + b)\bigr)^2}
            \;\le\; \delta.


        As soon as adding :math:`i+1` would violate the chosen inequality, we stop and
        take :math:`i_{\max} = i`. We then refit :math:`(m,b)` on
        :math:`\{i_0,\dots,i_{\max}\}` to produce the final slope/intercept returned.

    """
    # 1) Normalize inputs to unitless numpy arrays in A/m
    H = me._entity.from_compatible("ExternalMagneticField", "A / m", H=H, enforce_unit=True)
    M = me._entity.from_compatible(
        "Magnetization",
        "A / m",
        compatible_entities=("SpontaneousMagnetization",),
        M=M,
        enforce_unit=True,
    )
    margin = me._entity.from_compatible("Magnetization", "A / m", margin=margin, enforce_unit=True)

    H_arr = H.value
    M_arr = M.value
    margin_val = margin.value

    # 2) Basic sanity checks
    if H_arr.shape != M_arr.shape:
        raise ValueError("`H` and `M` must have the same shape.")
    if len(H_arr) < min_points:
        raise ValueError(f"Need at least {min_points} points; got {len(H_arr)}.")
    if method not in {"maxdev", "rms"}:
        raise ValueError("`method` must be either 'maxdev' or 'rms'.")

    # 3) Check monotonicity and reverse if strictly decreasing
    _check_monotonicity(H_arr)
    increasing = np.all(np.diff(H_arr) >= 0)
    decreasing = np.all(np.diff(H_arr) <= 0)

    if decreasing and not increasing:
        H_proc = H_arr[::-1].copy()
        M_proc = M_arr[::-1].copy()
        reversed_flag = True
    else:
        H_proc = H_arr
        M_proc = M_arr
        reversed_flag = False

    # 4) Find index of H closest to zero in the processed array
    start_idx = int(np.argmin(np.abs(H_proc)))

    # 5) Grow the window
    last_valid = start_idx
    n_total = len(H_proc)

    for end in range(start_idx + min_points - 1, n_total):
        H_seg = H_proc[start_idx : end + 1]
        M_seg = M_proc[start_idx : end + 1]

        # Fit line: M ≈ m * H + b
        m_try, b_try = np.polyfit(H_seg, M_seg, 1)
        residuals = M_seg - (m_try * H_seg + b_try)

        if method == "maxdev":
            # Check if every point is within margin
            if np.max(np.abs(residuals)) <= margin_val:
                last_valid = end
            else:
                break

        else:  # method == "rms"
            # Compute RMS error
            rmse = np.sqrt(np.mean(residuals**2))
            if rmse <= margin_val:
                last_valid = end
            else:
                break

    # 6) If no extension beyond start_idx, fail
    if last_valid == start_idx:
        raise ValueError(f"No linear segment found with method='{method}'.")

    # 7) Final fit on the maximal valid window
    H_final = H_proc[start_idx : last_valid + 1]
    M_final = M_proc[start_idx : last_valid + 1]
    m_opt, b_opt = np.polyfit(H_final, M_final, 1)

    # 8) Map the final index back if reversed
    if reversed_flag:
        orig_idx = len(H_proc) - 1 - last_valid
        Hmax_val = H_arr[orig_idx]
    else:
        Hmax_val = H_arr[last_valid]

    # 9) Return a single LinearSegmentProperties
    return LinearSegmentProperties(
        Mr=me.Entity("Remanence", b_opt),
        Hmax=me.Entity("ExternalMagneticField", Hmax_val),
        gradient=m_opt * u.dimensionless_unscaled,
        _H=me.Entity("ExternalMagneticField", H.value, unit="A/m"),
        _M=me.Entity("Magnetization", M.value, unit="A/m"),
    )
