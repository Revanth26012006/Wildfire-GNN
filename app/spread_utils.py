import numpy as np

def compute_uv_from_speed_dir(speed, direction_deg):
    """
    Convert wind speed & direction (degrees)
    to u and v components.
    """
    theta = np.deg2rad(direction_deg)
    u = speed * np.cos(theta)
    v = speed * np.sin(theta)
    return u, v


def compute_direction_bias(node_lat, node_lon,
                           neigh_lat, neigh_lon,
                           wind_u, wind_v):
    """
    Returns alignment score between
    spread direction and wind direction.
    """

    dx = neigh_lon - node_lon
    dy = neigh_lat - node_lat

    spread_vec = np.array([dx, dy])
    wind_vec = np.array([wind_u, wind_v])

    if np.linalg.norm(spread_vec) == 0:
        return 0.0

    spread_vec = spread_vec / np.linalg.norm(spread_vec)
    wind_vec = wind_vec / (np.linalg.norm(wind_vec) + 1e-6)

    alignment = np.dot(spread_vec, wind_vec)

    return max(0.0, alignment)
