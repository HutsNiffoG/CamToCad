"""Analytische testmeshes zoals de vrije vorm ze maakt (voor test_primitives en test_turning)."""

import numpy as np

from camtocad import freeform, primitives


def sdf_mesh(fn, lo, hi, h=0.5, noise=0.03, seed=0) -> freeform.Mesh:
    """Een mesh zoals de vrije vorm hem maakt (surface nets, op het nulniveau gezet, licht gladgestreken) van een
    analytisch veld (positief binnen), met wat ruis langs de normaal zoals van stereo."""
    xs = [np.arange(lo[k], hi[k] + h / 2, h) for k in range(3)]
    P = np.stack(np.meshgrid(*xs, indexing="ij"), axis=-1)
    fld = freeform.Field(np.array(lo, float), h, np.minimum(fn(P), P[..., 2]).astype(np.float32))  # de mat sluit af
    mesh = freeform.smooth(freeform.snap_to_surface(freeform.surface_nets(fld), fld), iters=2)
    if noise:
        n = primitives.vertex_normals(mesh)
        lift = mesh.V[:, 2] > 1e-6  # op de mat blijft op de mat
        V = mesh.V + lift[:, None] * noise * np.random.default_rng(seed).standard_normal(len(mesh.V))[:, None] * n
        mesh = freeform.Mesh(V, mesh.F)
    return mesh


def box(P, lo, hi):
    return np.min(np.concatenate([P - np.array(lo), np.array(hi) - P], axis=-1), axis=-1)


def cylinder(P, p, a, r, t0, t1):
    a = np.array(a, float) / np.linalg.norm(a)
    q = P - np.array(p)
    t = q @ a
    radial = np.linalg.norm(q - t[..., None] * a, axis=-1)
    return np.minimum(r - radial, np.minimum(t - t0, t1 - t))
