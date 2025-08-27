def find_peaks(x, height):
# _argmaxima1d expects array of dtype 'float64'
    peaks, left_edges, right_edges = _local_maxima_1d(x)
    properties = {}

    if height is not None:
        # Evaluate height condition
        peak_heights = x[peaks]
        hmin, hmax = _unpack_condition_args(height, x, peaks)
        keep = _select_by_property(peak_heights, hmin, hmax)
        peaks = peaks[keep]
        properties["peak_heights"] = peak_heights
        properties = {key: array[keep] for key, array in properties.items()}

    return peaks, properties