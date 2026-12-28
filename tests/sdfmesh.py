"""Analytische testmeshes zoals de vrije vorm ze maakt (voor test_primitives en test_turning), en foto's met exacte
maskers van een solid (voor test_extrusion en test_turning)."""

import math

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


def exact_views(solid, target=(30, 20, 15), elevations=(25.0, 40.0), step=20.0):
    """Foto's met exacte maskers (het silhouet van het solid) rondom, op twee hoogtes; de mat op z = 0 en het
    assenstelsel van het onderdeel = dat van de mat."""
    from camtocad import freeform
    from camtocad.calib import Pose
    from camtocad.masks import ViewMasks
    from camtocad.render import look_at, tessellate
    V, F = tessellate(solid, 0.01, 0.05)
    mesh = freeform.Mesh(V, F)
    K = np.array([[900.0, 0.0, 400.0], [0.0, 900.0, 300.0], [0.0, 0.0, 1.0]])
    views = []
    for el in elevations:
        for az in np.arange(0.0, 360.0, step):
            e, a = math.radians(el), math.radians(az)
            c = np.array(target) + 250 * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
            R, t = look_at(c, target)
            fg = freeform.silhouette(mesh, Pose(f"{el:.0f}_{az:.0f}", R, t), K, (800, 600))
            views.append((Pose(f"{el:.0f}_{az:.0f}", R, t), ViewMasks(fg=fg, bg=~fg, valid=np.ones_like(fg), edge_bg=~fg)))
    return views, K
