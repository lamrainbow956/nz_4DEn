import numpy as np


def build_time_aggregation_matrix(raw_times, agg_times):
    raw_times = np.asarray(raw_times)
    agg_times = np.asarray(agg_times)

    aggregation = np.zeros((len(agg_times), len(raw_times)), dtype=float)
    for row, start in enumerate(agg_times):
        if row + 1 < len(agg_times):
            stop = agg_times[row + 1]
        else:
            if len(agg_times) >= 2:
                stop = start + (agg_times[-1] - agg_times[-2])
            else:
                stop = start + np.timedelta64(3, "h")

        members = np.where((raw_times >= start) & (raw_times < stop))[0]
        if members.size:
            aggregation[row, members] = 1.0 / float(members.size)

    return aggregation


def build_region_shape_operator(reference_flux, region_map):
    reference_flux = np.asarray(reference_flux, dtype=float)
    region_defs = region_map["regions"]

    n_grid = reference_flux.shape[-1]
    n_regions = len(region_defs)
    shape_operator = np.zeros((n_grid, n_regions), dtype=float)
    template = np.abs(reference_flux).mean(axis=0)

    for col, region in enumerate(region_defs):
        indices = np.asarray(region["jacobian_indices"], dtype=int)
        if indices.size == 0:
            raise ValueError("Region definition has empty jacobian_indices")
        weights = template[indices]
        if np.allclose(weights.sum(), 0.0):
            weights = np.ones(indices.size, dtype=float)
        shape_operator[indices, col] = weights / weights.sum()

    return shape_operator


def apply_raw_observation_operator(x_prior_raw, z, shape_operator, h_raw, aggregation):
    x_raw = np.asarray(x_prior_raw, dtype=float) + np.asarray(shape_operator, dtype=float).dot(
        np.asarray(z, dtype=float)
    )
    y_hat_raw = np.asarray(h_raw, dtype=float).dot(x_raw)
    return np.asarray(aggregation, dtype=float).dot(y_hat_raw)
