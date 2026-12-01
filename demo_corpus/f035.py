def minmax_scale(values):
    lo, hi = min(values), max(values)
    return [(v-lo)/(hi-lo) if hi != lo else 0 for v in values]
