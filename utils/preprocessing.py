import numpy as np

def fillna_zero(x):
    return np.nan_to_num(x, nan=0.0)
