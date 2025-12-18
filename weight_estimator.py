# weight_estimator.py

import numpy as np

def estimate_weight(bird_sizes, scale_factor=0.05):
    """
    Estimate total weight of birds using bounding box sizes
    """
    if not bird_sizes:
        return 0
    avg_size = np.mean(bird_sizes)
    total_weight = len(bird_sizes) * avg_size * scale_factor
    return round(total_weight, 2)
