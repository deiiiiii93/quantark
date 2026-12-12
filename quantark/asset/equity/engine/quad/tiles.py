"""Apply a short, translation-invariant QUAD kernel to tiles of adjacent cells."""

import numpy as np


def tile_matrix(kernel, width, halo=None):
    """Matrix for ``width`` outputs, including a halo of ``band`` source cells on each side.

    ``kernel[band + source - target, q, r]`` maps source node q to target node r.
    Each column block is the previous one shifted down one cell. The scalar V1
    stencil is the order-one case of the V2 cell operator.
    """
    length, order, _ = kernel.shape
    band = length // 2
    extra = 0 if halo is None else halo - band
    rows = length + width - 1 + 2 * extra
    padded = np.zeros((rows + width - 1, order, order))
    padded[width - 1 + extra:rows - extra] = kernel
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)
    return windows[..., ::-1].transpose(0, 1, 3, 2).copy().reshape(rows * order, width * order)


def convolve_tiles(values, matrix, *, edge, bases=None):
    """Apply a cached tile matrix to (rows, cells, order), extending by the edge cells or zeros."""
    rows, cells, order = values.shape
    if not rows:
        return np.empty_like(values)
    width = (matrix.shape[1] if bases is None else bases[0].shape[0]) // order
    band = ((matrix.shape[0] // order - width) // 2 if bases is None
            else width * (matrix.shape[0] // matrix.shape[1] - 1) // 2)
    count = (cells + width - 1) // width
    padded = np.zeros((rows, count * width + 2 * band, order))
    padded[:, band:band + cells] = values
    if edge:
        padded[:, :band] = values[:, :1]
        padded[:, band + cells:] = values[:, -1:]
    data = padded.reshape(rows, -1) if bases is None else padded.reshape(rows, -1, width * order) @ bases[0]
    blocks = np.ndarray((rows, count, matrix.shape[0]), buffer=data,
                        strides=(data.strides[0], matrix.shape[1] * data.itemsize, data.itemsize)).copy()
    result = blocks.reshape(rows * count, -1) @ matrix
    if bases is not None:
        result = result @ bases[1].T
    return result.reshape(rows, -1, order)[:, :cells]
