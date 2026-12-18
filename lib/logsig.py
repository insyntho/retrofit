"""Exact depth-3 Chen-Lyons path signatures and Lyndon log-signatures in R^3.

Operates on 3-channel paths ``X`` of shape ``(T, 3)`` (in particular the
canonical object path ``[grid, f*, sigma]``), producing the exact 14-dimensional
depth-3 log-signature in the Lyndon Hall-bracket basis:

- Level 1 (3 coords): ``0, 1, 2``
- Level 2 (3 coords): ``[0, 1], [0, 2], [1, 2]``
- Level 3 (8 coords):
  ``001 -> [0, [0, 1]]``, ``002 -> [0, [0, 2]]``, ``011 -> [[0, 1], 1]``,
  ``012 -> [0, [1, 2]]``, ``021 -> [[0, 2], 1]``, ``022 -> [[0, 2], 2]``,
  ``112 -> [1, [1, 2]]``, ``122 -> [[1, 2], 2]``
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lib.object_field import AnalogObject

Signature3 = tuple[np.ndarray, np.ndarray, np.ndarray]

LOGSIG_DIM_D3: int = 14


def _build_lyndon_basis_d3() -> tuple[np.ndarray, np.ndarray]:
    """Construct the exact ``27 x 8`` depth-3 Lyndon Hall-bracket basis and its left-inverse."""
    e = np.eye(3, dtype=np.float64)

    def br11(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.multiply.outer(a, b) - np.multiply.outer(b, a)

    def br12(a: np.ndarray, bc: np.ndarray) -> np.ndarray:
        return np.multiply.outer(a, bc) - np.multiply.outer(bc, a)

    def br21(ab: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.multiply.outer(ab, c) - np.multiply.outer(c, ab)

    basis_tensors = (
        br12(e[0], br11(e[0], e[1])),  # 001 -> [0, [0, 1]]
        br12(e[0], br11(e[0], e[2])),  # 002 -> [0, [0, 2]]
        br21(br11(e[0], e[1]), e[1]),  # 011 -> [[0, 1], 1]
        br12(e[0], br11(e[1], e[2])),  # 012 -> [0, [1, 2]]
        br21(br11(e[0], e[2]), e[1]),  # 021 -> [[0, 2], 1]
        br21(br11(e[0], e[2]), e[2]),  # 022 -> [[0, 2], 2]
        br12(e[1], br11(e[1], e[2])),  # 112 -> [1, [1, 2]]
        br21(br11(e[1], e[2]), e[2]),  # 122 -> [[1, 2], 2]
    )
    b_lyn = np.column_stack([t.ravel() for t in basis_tensors]).astype(np.float64)
    p_lyn = np.linalg.pinv(b_lyn)
    return b_lyn, p_lyn


B_LYN, P_LYN = _build_lyndon_basis_d3()
_P_LYN_T: np.ndarray = np.ascontiguousarray(P_LYN.T)


def step_signature_d3(dx: np.ndarray) -> Signature3:
    """Exact depth-3 signature ``exp(dx)`` for step increment(s) ``dx`` of shape ``(..., 3)``."""
    arr = np.asarray(dx, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected dx with last dimension 3, got shape {arr.shape}.")
    s1 = arr
    s2 = 0.5 * (arr[..., :, None] * arr[..., None, :])
    s3 = (1.0 / 6.0) * (
        arr[..., :, None, None] * arr[..., None, :, None] * arr[..., None, None, :]
    )
    return s1, s2, s3


def chen_combine_d3(a: Signature3, b: Signature3) -> Signature3:
    """Exact Chen tensor product ``A (x) B`` truncated at depth 3 in ``T_3(R^3)``."""
    a1, a2, a3 = a
    b1, b2, b3 = b
    c1 = a1 + b1
    c2 = a2 + a1[..., :, None] * b1[..., None, :] + b2
    c3 = (
        a3
        + a2[..., :, :, None] * b1[..., None, None, :]
        + a1[..., :, None, None] * b2[..., None, :, :]
        + b3
    )
    return c1, c2, c3


def _reduce_signatures_d3(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> Signature3:
    """Associative binary-tree Chen reduction over axis 0 for non-empty step arrays."""
    k = s1.shape[0]
    while k > 1:
        half = k // 2
        even = (s1[: 2 * half : 2], s2[: 2 * half : 2], s3[: 2 * half : 2])
        odd = (s1[1 : 2 * half : 2], s2[1 : 2 * half : 2], s3[1 : 2 * half : 2])
        c1, c2, c3 = chen_combine_d3(even, odd)
        if k % 2 == 1:
            s1 = np.concatenate((c1, s1[-1:]), axis=0)
            s2 = np.concatenate((c2, s2[-1:]), axis=0)
            s3 = np.concatenate((c3, s3[-1:]), axis=0)
        else:
            s1, s2, s3 = c1, c2, c3
        k = s1.shape[0]
    return s1[0], s2[0], s3[0]


def path_signature_d3(X: np.ndarray) -> Signature3:  # noqa: N803
    """Exact depth-3 signature of a 3D piecewise-linear path ``X`` of shape ``(T, 3)``."""
    pts = np.asarray(X, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected path X of shape (T, 3), got {pts.shape}.")
    if pts.shape[0] <= 1:
        return (
            np.zeros(3, dtype=np.float64),
            np.zeros((3, 3), dtype=np.float64),
            np.zeros((3, 3, 3), dtype=np.float64),
        )
    dx = np.diff(pts, axis=0)
    s1, s2, s3 = step_signature_d3(dx)
    return _reduce_signatures_d3(s1, s2, s3)


def signature_to_logsig_d3(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
    """Project a depth-3 signature ``(s1, s2, s3)`` to its exact 14D Lyndon log-signature."""
    a1 = np.asarray(s1, dtype=np.float64)
    a2 = np.asarray(s2, dtype=np.float64)
    a3 = np.asarray(s3, dtype=np.float64)

    # Tensor logarithm log(1 + X) = X - X^2 / 2 + X^3 / 3 truncated at grade 3.
    l1 = a1
    a1_outer = a1[..., :, None] * a1[..., None, :]
    l2 = a2 - 0.5 * a1_outer
    l2_coords = np.stack(
        (
            0.5 * (l2[..., 0, 1] - l2[..., 1, 0]),
            0.5 * (l2[..., 0, 2] - l2[..., 2, 0]),
            0.5 * (l2[..., 1, 2] - l2[..., 2, 1]),
        ),
        axis=-1,
    )

    s1_s2 = a1[..., :, None, None] * a2[..., None, :, :]
    s2_s1 = a2[..., :, :, None] * a1[..., None, None, :]
    s1_cubed = a1_outer[..., :, :, None] * a1[..., None, None, :]
    l3 = a3 - 0.5 * (s1_s2 + s2_s1) + (1.0 / 3.0) * s1_cubed

    l3_flat = l3.reshape(*a1.shape[:-1], 27)
    l3_coords = l3_flat @ _P_LYN_T

    return np.concatenate((l1, l2_coords, l3_coords), axis=-1)


def path_logsig_d3(X: np.ndarray) -> np.ndarray:  # noqa: N803
    """Compute the exact 14D depth-3 Lyndon log-signature of path ``X`` of shape ``(T, 3)``."""
    s1, s2, s3 = path_signature_d3(X)
    return signature_to_logsig_d3(s1, s2, s3)


def chunked_logsig_d3(
    X: np.ndarray,  # noqa: N803
    n_chunks: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition ``X`` into ``n_chunks`` contiguous overlapping-endpoint sub-paths.

    Every elementary increment of ``X`` belongs to exactly one chunk, so the
    Chen product of all chunk signatures equals ``path_signature_d3(X)`` exactly.

    Returns
    -------
    chunk_logsigs:
        Array of shape ``(n_chunks, 14)`` with per-chunk Lyndon log-signatures.
    global_logsig:
        Array of shape ``(14,)`` with the exact global Lyndon log-signature.
    """
    pts = np.asarray(X, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected path X of shape (T, 3), got {pts.shape}.")
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1, got {n_chunks}.")

    t_len = pts.shape[0]
    edges = np.round(np.linspace(0, max(t_len - 1, 0), n_chunks + 1)).astype(np.int64)

    c_s1 = np.zeros((n_chunks, 3), dtype=np.float64)
    c_s2 = np.zeros((n_chunks, 3, 3), dtype=np.float64)
    c_s3 = np.zeros((n_chunks, 3, 3, 3), dtype=np.float64)

    for c in range(n_chunks):
        start = int(edges[c])
        end = int(edges[c + 1])
        s1, s2, s3 = path_signature_d3(pts[start : end + 1])
        c_s1[c] = s1
        c_s2[c] = s2
        c_s3[c] = s3

    chunk_logsigs = signature_to_logsig_d3(c_s1, c_s2, c_s3)
    g1, g2, g3 = _reduce_signatures_d3(c_s1, c_s2, c_s3)
    global_logsig = signature_to_logsig_d3(g1, g2, g3)
    return chunk_logsigs, global_logsig


def object_path(obj: AnalogObject) -> np.ndarray:
    """Assemble the canonical ``(M, 3)`` path ``[grid, f*, sigma]`` from an ``AnalogObject``."""
    return np.column_stack((obj.grid, obj.f, obj.sigma))
