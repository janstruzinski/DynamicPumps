from math import inf, isfinite
from scipy import integrate
from scipy.optimize import toms748

def get_dP_from_H(fluid, H, p_0, T_0):
    """A function to get pressure rise from head.

    For positive head, the pressure bracket expands up to the fluid model's maximum pressure when available.
    A pressure drop is bounded by the minimum absolute pressure supplied by the fluid model, when available.

    :param Fluid fluid: Fluid object
    :param float or int H: Pump head, m.
    :param float or int p_0: Initial pressure with respect to which pump head is given, Pa.
    :param float or int T_0: Flow temperature, K.

    :return: Pressure difference from pump head, Pa.
    :rtype: float
    """

    # First create a residual function to be solved
    def residual(dp):
        return get_H_from_dp(fluid, dp, p_0, T_0) - H
    # Get first estimate of dp
    rho = fluid.get_density(p_0, T_0)
    dp_estimate = rho * H * 9.80665
    lower_bound = min(0, 2*dp_estimate)
    upper_bound = max(0, 2*dp_estimate)
    # Look up the pressure floor in the case of negative head. This keep the pressure within the fluid model's range.
    if H < 0:
        p_min = fluid.get_min_pressure(p_0, T_0)
        # Raise the lower bound if the initial estimate reaches or falls below the pressure floor.
        if p_min is not None and lower_bound <= p_min - p_0:
            lower_bound = p_min - p_0
            # Raise an error if the pressure floor allows no drop or a drop is too small to reach the pressure target.
            if lower_bound >= 0 or residual(lower_bound) > 0:
                raise ValueError(f"Head {H:g} m requires an outlet pressure below "
                                 f"{p_min:g} Pa absolute at {T_0:g} K, which is not accepted by CoolProp")
    # Cap the upper bound in the case of positive head at the fluid model's pressure ceiling, when available.
    elif H > 0:
        p_max = getattr(fluid, "max_pressure", None)
        max_rise = p_max - p_0 if p_max is not None else inf
        upper_bound = min(upper_bound, max_rise)

        # Double the upper bound as needed, up to the ceiling. The residual at zero pressure rise is negative.
        for _ in range(64):
            # Stop before evaluating fluid properties at a nonfinite pressure.
            if not isfinite(upper_bound):
                raise ValueError("Could not find a finite upper bound for the pressure rise.")
            # Accept a positive upper bound once its residual reaches zero or becomes positive.
            if upper_bound > 0 and residual(upper_bound) >= 0:
                break
            # Reject the head if the pressure ceiling has been reached without a valid bracket.
            if upper_bound >= max_rise:
                raise ValueError(f"Head {H:g} m requires an outlet pressure above "
                                 f"{p_max:g} Pa absolute at {T_0:g} K, beyond the fluid model's pressure limit")
            upper_bound = min(2 * upper_bound, max_rise)
        # Report that bracketing failed if every trial is exhausted.
        else:
            raise RuntimeError("Could not bracket the pressure rise after 64 trials.")

    # If H is zero, then dP is also zero
    if H == 0: dp = 0
    # Otherwise solve for dp
    else: dp = toms748(f=residual, a=lower_bound, b=upper_bound)
    return dp

def get_H_from_dp(fluid, pressure_rise, p_0, T_0):
    """A function to get head from pressure rise

    :param Fluid fluid: Fluid object
    :param float or int pressure_rise: Pump pressure rise, Pa.
    :param float or int p_0: Initial pressure with respect to which pump head is given, Pa.
    :param float or int T_0: Flow temperature, K.

    :return: Pump head, m.
    :rtype: float
    """

    # If pressure rise is 0 Pa, head is also zero
    if pressure_rise == 0: H = 0
    # Otherwise integrate dp / (density * g) from p_0 to p_1 = p_0 + pressure_rise to get head
    else: H = integrate.quad(lambda p: 1 / fluid.get_density(p, T_0), p_0, p_0 + pressure_rise)[0] / 9.80665
    return H