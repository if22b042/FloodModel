import numpy as np
import pandas as pd

def compute_hydro_signatures(discharge_series, precip_series, dates):
    """
    Compute hydrological signatures from daily discharge & precipitation.
    discharge_series: list/array of daily discharge [mm/day]
    precip_series: list/array of daily precipitation [mm/day]
    dates: list/array of datetime.date
    Returns: dict of hydro signatures
    """
    q = np.array(discharge_series, dtype=float)
    p = np.array(precip_series, dtype=float)
    q = q[~np.isnan(q)]
    p = p[~np.isnan(p)]

    results = {}

    if len(q) == 0:
        return results

    results["q_mean"] = np.mean(q)

    if np.mean(p) > 0:
        results["runoff_ratio"] = np.mean(q) / np.mean(p)
    else:
        results["runoff_ratio"] = np.nan

    # Flow duration curve slope (log Q33 - log Q66)
    q_sorted = np.sort(q)[::-1]
    q33 = np.percentile(q, 33)
    q66 = np.percentile(q, 66)
    results["slope_fdc"] = (np.log10(q33) - np.log10(q66)) if q33 > 0 and q66 > 0 else np.nan

    # Baseflow Index (simple digital filter, Ladson 2013 variant)
    alpha = 0.925
    baseflow = np.zeros_like(q)
    for i in range(1, len(q)):
        baseflow[i] = (alpha * baseflow[i-1] + (1+alpha)/2 * (q[i]-q[i-1]))
        baseflow[i] = min(baseflow[i], q[i])  # cannot exceed total flow
    results["baseflow_index"] = np.sum(baseflow) / np.sum(q) if np.sum(q) > 0 else np.nan

    # Half flow date (day of year when cumulative Q = 50% of annual total)
    cum_q = np.cumsum(q)
    half_idx = np.where(cum_q >= 0.5 * cum_q[-1])[0][0]
    results["hfd_mean"] = dates[half_idx].timetuple().tm_yday

    # Quantiles
    results["Q5"] = np.percentile(q, 5)
    results["Q95"] = np.percentile(q, 95)

    # High-flow and low-flow
    q_median = np.median(q)
    q_mean = np.mean(q)

    high_thresh = 9 * q_median
    low_thresh = 0.2 * q_mean

    high_days = q > high_thresh
    low_days = q < low_thresh
    zero_days = q == 0

    def count_durations(mask):
        count, current = [], 0
        for val in mask:
            if val:
                current += 1
            elif current > 0:
                count.append(current)
                current = 0
        if current > 0:
            count.append(current)
        return count

    results["high_q_freq"] = np.sum(high_days)
    results["high_q_dur"] = np.mean(count_durations(high_days)) if np.any(high_days) else 0
    results["low_q_freq"] = np.sum(low_days)
    results["low_q_dur"] = np.mean(count_durations(low_days)) if np.any(low_days) else 0
    results["zero_q_freq"] = 100 * np.sum(zero_days) / len(q)

    return results
