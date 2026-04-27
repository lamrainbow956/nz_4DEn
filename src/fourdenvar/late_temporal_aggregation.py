import numpy as np


def _parse_step_hours(step):
    step_str = str(step).strip().lower()
    if step_str.endswith("h"):
        step_str = step_str[:-1]
    return int(float(step_str))


def build_cycle_observation_aggregation_matrix(obs_hours, sub_daily_agg, n_stations, reduction="mean"):
    step_hours = _parse_step_hours(sub_daily_agg)
    obs_hours = [int(hour) for hour in obs_hours]
    if any(hour <= 0 for hour in obs_hours):
        raise ValueError(f"obs_hours must be positive integers, got {obs_hours}")
    n_hourly = len(obs_hours) * int(n_stations)

    raw_bucket_ids = [(hour - 1) // step_hours for hour in obs_hours]
    unique_bucket_ids = sorted(set(raw_bucket_ids))
    bucket_lookup = {bucket_id: idx for idx, bucket_id in enumerate(unique_bucket_ids)}
    bucket_ids = [bucket_lookup[bucket_id] for bucket_id in raw_bucket_ids]
    n_buckets = len(unique_bucket_ids)
    matrix = np.zeros((n_buckets * int(n_stations), n_hourly), dtype=float)
    if reduction not in {"sum", "mean"}:
        raise ValueError(f"Unsupported reduction '{reduction}', expected 'sum' or 'mean'")

    bucket_counts = {bucket_id: bucket_ids.count(bucket_id) for bucket_id in range(n_buckets)}

    for obs_idx, bucket_id in enumerate(bucket_ids):
        for station_idx in range(int(n_stations)):
            row = bucket_id * int(n_stations) + station_idx
            col = obs_idx * int(n_stations) + station_idx
            weight = 1.0
            if reduction == "mean":
                weight = 1.0 / float(bucket_counts[bucket_id])
            matrix[row, col] = weight

    return matrix


def aggregate_hourly_obs_to_cycle_space(hourly_obs, obs_hours, sub_daily_agg, reduction="mean"):
    hourly_obs = np.asarray(hourly_obs, dtype=float)
    if hourly_obs.ndim != 2:
        raise ValueError(
            f"Expected hourly_obs with shape (n_obs_hourly, n_station), got {hourly_obs.shape}"
        )

    matrix = build_cycle_observation_aggregation_matrix(
        obs_hours=obs_hours,
        sub_daily_agg=sub_daily_agg,
        n_stations=hourly_obs.shape[1],
        reduction=reduction,
    )
    flattened = hourly_obs.reshape(-1)
    aggregated = matrix @ flattened
    return aggregated.reshape(-1, hourly_obs.shape[1])
