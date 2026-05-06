import numpy as np

def auto_thresh(probs):
    return np.percentile(probs, 90)

def compute_risk_level(p, probs):
    p95 = np.percentile(probs, 95)
    p90 = np.percentile(probs, 90)
    p75 = np.percentile(probs, 75)

    if p >= p95:
        return "Extreme"
    elif p >= p90:
        return "High"
    elif p >= p75:
        return "Moderate"
    else:
        return "Low"
