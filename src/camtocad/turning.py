"""Draaideel (v0.19, V18): een onderdeel dat om een as gedraaid is (een as, pen, bus of knop), als parametrisch model.

Route A maakt modellen van platte onderdelen. Een liggende as is niet plat en wordt een vrije vorm: een mesh, met
daarin de herkende vlakken en cilinders (primitives.py). Liggen die cilinders op één as, en verklaren ze samen met
de vlakken loodrecht op die as (de schouders en de kopse kanten) het gemeten oppervlak, dan is het een draaideel:
een profiel (de straal langs de as) dat rondgedraaid het onderdeel geeft. Dat profiel wordt een CadQuery-model met
benoemde maten, zoals bij route A: diameters en lengtes, gesnapt naar hele of halve mm als dat aannemelijk is.

1. De as: de cilinders rondom die op één lijn liggen (binnen 2° en 1 mm), samen gefit: één as, per cilinder een
   straal (kleinste kwadraten, robuust). Ligt de as binnen 3° van X, Y of Z en past het daar even goed, dan precies
   daarlangs. Een as die een fractie scheef ligt (een getrapte as rust op twee diameters), blijft scheef.
2. Het profiel: de cilinders op volgorde langs de as. Een vlak loodrecht op de as legt een grens (een schouder, een
   kopse kant); waar er geen is, het midden van het gat ertussen, of het uiterste van de mesh. Loopt het oppervlak
   tussen het eind van een cilinder en zo'n grens recht af (een kegel van minstens 1,2 mm en 2,5 roostercellen: een
   kleinere is niet te onderscheiden van de rand die de mesh afrondt), dan is dat een faas.
3. De toets: van het met stereo gemeten oppervlak moet minstens 90% binnen 0,5 mm van het rondgedraaide profiel
   liggen. De pijplijn toetst daarna ook de silhouetten in de foto's.
4. De maten: per trap de diameter, de plaats van elke grens vanaf de begin-kant (gesnapt; de lengtes zijn de
   verschillen), de totale lengte, per faas de grootte, en een doorgaande boring.
"""

from __future__ import annotations

import inspect
import math
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from . import __version__
from .freeform import Mesh
from .primitives import (
    AXES,
    TOL_MM,
    Shape,
    _basis,
    _unit,
    axis_label,
    vertex_areas,
)
from .snapping import Snap, length_candidates, radius_candidates, snap

# de namen van de maten van een draaideel (voor de stresstest)
NAME_RE = re.compile(r"^(diameter \d+|lengte \d+|totale lengte|boring diameter|faas (begin|eind|grens \d+)"
                     r"( lengte| diepte)?)$")
COAXIAL_DEG = 2.0  # zo evenwijdig moeten de cilinders van één draaideel zijn
COAXIAL_MM = 1.0  # en zo dicht bij elkaars as liggen
MIN_COVERAGE_DEG = 180.0  # een cilinder 'rondom' (de onderkant van een liggende as ziet geen foto)
PLANE_DEG = 3.0  # een vlak loodrecht op de as: binnen zoveel graden
AXIS_SNAP_DEG = 3.0
SAME_R_MM = 0.3  # twee cilinders naast elkaar met (bijna) dezelfde straal zijn één trap
NEAR_MM = 1.5  # zo ver mag een grensvlak voorbij het eind van een cilinder liggen (de mesh rondt randen af)
GAP_MM = 2.5  # een groter gat tussen twee trappen zonder vlak of kegel: niet verklaard
CHAMFER_MIN_MM = 1.2  # een kleinere faas (en minder dan 2,5 roostercellen) is niet te onderscheiden van de rand die
CHAMFER_CELLS = 2.5  # de mesh afrondt (surface nets en gladstrijken ronden een scherpe rand ~1-2 cellen af)
CONE_RMS_MM = 0.25
EXPLAIN_MM = 0.5  # een hoekpunt ligt op het model als het zo dicht bij het rondgedraaide profiel ligt
MIN_EXPLAINED = 0.9  # zo'n deel van het gemeten oppervlak moet op het model liggen
SNAP_CANDIDATES = {"diameter": length_candidates, "plaats": length_candidates, "faas": radius_candidates}


@dataclass
class Turned:
    """Een draaideel in het assenstelsel van het onderdeel: de as door `p` (bij de begin-kant, t = 0) in de richting
    `a`; grenzen `stations` (t, mm vanaf de begin-kant, de eerste is 0 en de laatste de totale lengte), per trap een
    diameter, fazen per grens (lengte langs de as, diepte) op de hoek van de grootste diameter, en een doorgaande
    boring (diameter, 0 = geen)."""

    p: np.ndarray
    a: np.ndarray
    stations: list[float]
    diameters: list[float]
    chamfers: dict[int, tuple[float, float]] = field(default_factory=dict)
    bore: float = 0.0
    from_plane: list[bool] = field(default_factory=list)  # per grens: uit een vlak (precies) of geschat
    explained: float = 0.0
    used: list[str] = field(default_factory=list)  # de vormen die in het model zitten
    unexplained: list[str] = field(default_factory=list)  # betrouwbare vormen die het model niet verklaart
    notes: list[str] = field(default_factory=list)

    @property
    def length(self) -> float:
        return self.stations[-1]

    def profile(self) -> list[tuple[float, float]]:
        return profiel_punten(self.stations, self.diameters, self.chamfers, self.bore)

    def orientation(self) -> str:
        ax = axis_label(self.a)
        if ax == "Z":
            return "staand (as langs Z)"
        if ax in ("X", "Y"):
            return f"liggend (as langs {ax})"
        tilt = math.degrees(math.asin(min(1.0, abs(float(self.a[2])))))
        return f"liggend, {tilt:.1f}° scheef" if tilt < 45 else f"schuin ({tilt:.0f}° uit de mat)"


def profiel_punten(posities, diameters, fazen=None, boring=0.0):
    """Het profiel van een draaideel als gesloten lijn (afstand langs de as, straal): van de begin-kant op de as (of
    de boring) langs de buitenkant naar de eindkant.

    posities: de grenzen langs de as, van de begin-kant (0) tot de eindkant (de totale lengte); diameters: per trap
    (één minder dan posities); fazen: {grens: (lengte langs de as, diepte)} op de hoek van de grootste diameter bij
    die grens; boring: diameter van een doorgaande boring (0: geen)."""
    fazen = fazen or {}
    rb = boring / 2.0
    stralen = [d / 2.0 for d in diameters]
    punten = [(posities[0], rb)]
    for i, x in enumerate(posities):
        links = stralen[i - 1] if i > 0 else rb
        rechts = stralen[i] if i < len(stralen) else rb
        lengte, diepte = fazen.get(i, (0.0, 0.0))
        if lengte > 0 and diepte > 0:
            if links > rechts:  # de hoek van de trap links van deze grens
                punten += [(x - lengte, links), (x, links - diepte), (x, rechts)]
            else:  # de hoek van de trap rechts ervan
                punten += [(x, links), (x, rechts - diepte), (x + lengte, rechts)]
        else:
            punten += [(x, links), (x, rechts)]
    schoon = []
    for q in punten:
        if not schoon or abs(q[0] - schoon[-1][0]) > 1e-9 or abs(q[1] - schoon[-1][1]) > 1e-9:
            schoon.append(q)
    if len(schoon) > 1 and abs(schoon[0][0] - schoon[-1][0]) < 1e-9 and abs(schoon[0][1] - schoon[-1][1]) < 1e-9:
        schoon.pop()
    return schoon


# ----------------------------------------------------------------------------- herkennen

def _line_dist(q: np.ndarray, p: np.ndarray, a: np.ndarray) -> float:
    d = q - p
    return float(np.linalg.norm(d - (d @ a) * a))


def _fit_coaxial(Vs: list[np.ndarray], ws: list[np.ndarray], p0: np.ndarray, a0: np.ndarray, r0: list[float],
                 fixed: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Eén as voor alle cilinders, per cilinder een straal (robuust). Geeft (p, a, stralen, rms)."""
    from scipy.optimize import least_squares
    a0 = _unit(a0)
    e1, e2 = _basis(a0)
    sws = [np.sqrt(w / w.mean()) for w in ws]
    k0 = 0 if fixed else 2

    def unpack(x):
        a = a0 if fixed else _unit(a0 + x[0] * e1 + x[1] * e2)
        return p0 + x[k0] * e1 + x[k0 + 1] * e2, a, x[k0 + 2:]

    def res(x):
        p, a, r = unpack(x)
        out = []
        for k, V in enumerate(Vs):
            q = V - p
            out.append((np.linalg.norm(q - np.outer(q @ a, a), axis=1) - r[k]) * sws[k])
        return np.concatenate(out)

    x0 = np.concatenate([np.zeros(k0 + 2), np.asarray(r0, float)])
    sol = least_squares(res, x0, loss="soft_l1", f_scale=TOL_MM, max_nfev=100)
    p, a, r = unpack(sol.x)
    return p, a, np.abs(r), float(np.sqrt(np.mean(res(sol.x) ** 2)))


def _cone(t: np.ndarray, rho: np.ndarray, w: np.ndarray, min_len: float) -> tuple[float, float, float] | None:
    """Rechte lijn rho = c0 + c1·t door de punten (robuust in twee rondes): (c0, c1, rms) of None."""
    if len(t) < 12 or np.ptp(t) < min_len:
        return None
    keep = np.ones(len(t), bool)
    for _ in range(2):
        A = np.column_stack([np.ones(keep.sum()), t[keep]])
        sw = np.sqrt(w[keep])
        c, *_ = np.linalg.lstsq(A * sw[:, None], rho[keep] * sw, rcond=None)
        r = rho - (c[0] + c[1] * t)
        keep = np.abs(r) < max(3 * np.sqrt(np.average(r[keep] ** 2, weights=w[keep])), 0.1)
        if keep.sum() < 12:
            return None
    rms = float(np.sqrt(np.average(r[keep] ** 2, weights=w[keep])))
    return float(c[0]), float(c[1]), rms


def detect(mesh: Mesh, shapes: list[Shape], stereo: np.ndarray | None = None) -> tuple[Turned | None, str]:
    """Is de mesh (assenstelsel van het onderdeel) een draaideel? Geeft (het model, '') of (None, waarom niet)."""
    W = vertex_areas(mesh)
    V = mesh.V
    cell = float(np.median(np.linalg.norm(V[mesh.F[:, 1]] - V[mesh.F[:, 0]], axis=1))) if len(mesh.F) else 0.5
    min_chamfer = max(CHAMFER_MIN_MM, CHAMFER_CELLS * cell)
    cyl = sorted((s for s in shapes if s.kind == "cilinder" and not s.hole and s.reliable
                  and s.coverage_deg >= MIN_COVERAGE_DEG), key=lambda s: -s.area)
    if not cyl:
        return None, "geen cilinder rondom"
    ref = cyl[0]
    members = [s for s in cyl if abs(float(s.a @ ref.a)) > math.cos(math.radians(COAXIAL_DEG))
               and _line_dist(s.p, ref.p, ref.a) < COAXIAL_MM]
    measured = stereo.astype(bool) if stereo is not None and len(stereo) == len(V) else np.ones(len(V), bool)
    # alleen de met stereo gemeten punten: waar alleen de silhouetten iets zeggen (de flank onder een liggende as) is
    # de mesh een fractie te vol, en binnen 0,3 mm hoort dat nog bij de cilinder
    sets = [s.idx[measured[s.idx]] if measured[s.idx].sum() >= max(50, 0.3 * len(s.idx)) else s.idx for s in members]
    Vs, ws = [V[i] for i in sets], [W[i] for i in sets]
    p, a, radii, rms = _fit_coaxial(Vs, ws, ref.p, ref.a, [s.r for s in members])
    a = a if a[int(np.argmax(np.abs(a)))] > 0 else -a  # de begin-kant links, voor, of op de mat
    ax = axis_label(a)
    notes = []
    if ax is not None:  # precies langs de as van het onderdeel, als het daar even goed past
        p2, a2, r2, rms2 = _fit_coaxial(Vs, ws, p, AXES[ax], list(radii), fixed=True)
        if rms2 <= 1.1 * rms + 0.01:
            p, a, radii, rms = p2, a2, r2, rms2
    if ax is None or abs(float(a @ AXES[ax])) < 1 - 1e-9:
        notes.append(f"de as ligt {math.degrees(math.acos(min(1.0, max(abs(float(a @ e)) for e in AXES.values())))):.1f}° "
                     "scheef (een getrapte as rust op twee diameters)")
    # langs de as: t (vanaf p) en de straal rho van elk hoekpunt
    q = V - p
    t_all = q @ a
    rho_all = np.linalg.norm(q - np.outer(t_all, a), axis=1)

    # de trappen: de cilinders op volgorde langs de as, met dezelfde straal naast elkaar samengevoegd
    steps = []
    for s, r in zip(members, radii):
        ts = t_all[s.idx]
        steps.append({"lo": float(np.percentile(ts, 1)), "hi": float(np.percentile(ts, 99)), "r": float(r),
                      "area": s.area, "names": [s.name]})
    steps.sort(key=lambda d: d["lo"] + d["hi"])
    merged = []
    for st in steps:
        if merged and abs(merged[-1]["r"] - st["r"]) < SAME_R_MM and st["lo"] - merged[-1]["hi"] < GAP_MM:
            m = merged[-1]
            m["r"] = (m["r"] * m["area"] + st["r"] * st["area"]) / (m["area"] + st["area"])
            m["hi"], m["area"], m["names"] = max(m["hi"], st["hi"]), m["area"] + st["area"], m["names"] + st["names"]
        else:
            merged.append(st)
    steps = merged
    for k in range(len(steps) - 1):
        if steps[k + 1]["lo"] < steps[k]["hi"] - 1.0:
            return None, "cilinders op dezelfde as overlappen langs de as"

    # vlakken loodrecht op de as: schouders en kopse kanten
    planes = []
    for s in shapes:
        if s.kind == "vlak" and s.reliable and abs(float(s.n @ a)) > math.cos(math.radians(PLANE_DEG)):
            planes.append({"t": float((s.c - p) @ a), "facing": 1 if float(s.n @ a) > 0 else -1, "area": s.area,
                           "rho": float(np.percentile(rho_all[s.idx], 98)), "name": s.name})

    def plane_between(lo: float, hi: float, facing: int) -> dict | None:
        c = [pl for pl in planes if lo <= pl["t"] <= hi and pl["facing"] == facing]
        return max(c, key=lambda pl: pl["area"]) if c else None

    used = [n for st in steps for n in st["names"]]
    t_lo, t_hi = float(np.percentile(t_all, 0.2)), float(np.percentile(t_all, 99.8))
    # de begin- en eindkant
    first, last = steps[0], steps[-1]
    start = plane_between(first["lo"] - 6.0, first["lo"] + NEAR_MM, -1)
    end = plane_between(last["hi"] - NEAR_MM, last["hi"] + 6.0, 1)
    b = [start["t"] if start else t_lo]
    from_plane = [start is not None]
    for pl in (start, end):
        if pl:
            used.append(pl["name"])
    chamfers: dict[int, tuple[float, float]] = {}
    # de schouders tussen de trappen
    for k in range(len(steps) - 1):
        left, right = steps[k], steps[k + 1]
        facing = 1 if left["r"] > right["r"] else -1
        pl = plane_between(left["hi"] - NEAR_MM, right["lo"] + NEAR_MM, facing)
        if pl is not None:
            b.append(pl["t"])
            from_plane.append(True)
            used.append(pl["name"])
            continue
        gap = right["lo"] - left["hi"]
        big, small = (left, right) if left["r"] > right["r"] else (right, left)
        sel = measured & (t_all > left["hi"]) & (t_all < right["lo"]) & (rho_all > small["r"] - 0.5) & (
            rho_all < big["r"] + 0.5)
        cone = _cone(t_all[sel], rho_all[sel], W[sel], min_chamfer) if gap >= min_chamfer else None
        if cone is not None and cone[2] < CONE_RMS_MM and abs(cone[1]) > 0.2:
            # een kegel: de grens waar hij de kleinste diameter raakt, de faas tot waar hij de grootste raakt
            tb = (small["r"] - cone[0]) / cone[1]
            tc = (big["r"] - cone[0]) / cone[1]
            b.append(float(tb))
            from_plane.append(False)
            chamfers[len(b) - 1] = (abs(tb - tc), big["r"] - small["r"])
            continue
        if gap > GAP_MM:
            return None, f"tussen twee trappen zit {gap:.1f} mm die geen vlak of kegel is"
        b.append(0.5 * (left["hi"] + right["lo"]))
        from_plane.append(False)
    b.append(end["t"] if end else t_hi)
    from_plane.append(end is not None)
    if any(b[i + 1] - b[i] < 0.5 for i in range(len(b) - 1)):
        return None, "de grenzen langs de as liggen niet op volgorde"

    # fazen aan de begin- en eindkant: tussen de kopse kant en het eind van de cilinder een rechte kegel
    for i, st, sign in ((0, first, 1), (len(b) - 1, last, -1)):
        edge = st["lo"] if sign > 0 else st["hi"]
        gap = (edge - b[i]) * sign
        if gap < min_chamfer:
            continue
        lo_t, hi_t = sorted((b[i], edge))
        sel = measured & (t_all > lo_t + 0.2) & (t_all < hi_t) & (rho_all < st["r"] + 0.3) & (
            rho_all > st["r"] - gap - 1.0)
        cone = _cone(t_all[sel], rho_all[sel], W[sel], min_chamfer)
        if cone is None or cone[2] > CONE_RMS_MM or cone[1] * sign <= 0.2:
            continue
        r_face = cone[0] + cone[1] * b[i]
        t_full = (st["r"] - cone[0]) / cone[1]
        length, depth = abs(t_full - b[i]), st["r"] - r_face
        if length >= min_chamfer and depth >= min_chamfer and depth < st["r"]:
            chamfers[i] = (float(length), float(depth))

    # een doorgaande boring op dezelfde as
    bore = 0.0
    for s in shapes:
        if s.kind == "cilinder" and s.hole and s.reliable and s.coverage_deg >= 270.0 and \
                abs(float(s.a @ a)) > math.cos(math.radians(COAXIAL_DEG)) and _line_dist(s.p, p, a) < COAXIAL_MM:
            ts = t_all[s.idx]
            if np.ptp(ts) > 0.6 * (b[-1] - b[0]):
                bore = 2 * s.r
                used.append(s.name)
                break

    t0 = b[0]
    model = Turned(p=p + t0 * a, a=a, stations=[x - t0 for x in b], diameters=[2 * st["r"] for st in steps],
                   chamfers=chamfers, bore=bore, from_plane=from_plane, used=used, notes=notes)
    if bore >= min(model.diameters) - 0.5:
        return None, "de boring is groter dan een trap"
    # de toets: ligt het gemeten oppervlak op het rondgedraaide profiel?
    dist = profile_distance(t_all - t0, rho_all, model.profile(), closed=bore > 0)
    on = dist < EXPLAIN_MM
    wm = W * measured
    model.explained = float((wm * on).sum() / max(wm.sum(), 1e-12))
    for s in shapes:
        if s.reliable and s.name not in used and s.area > 30.0 and np.average(on[s.idx], weights=W[s.idx]) < 0.5:
            model.unexplained.append(s.name)
    if model.explained < MIN_EXPLAINED:
        return None, f"het rondgedraaide profiel verklaart {100 * model.explained:.0f}% van het gemeten oppervlak"
    return model, ""


EDGE_MIX = 0.7  # de rand in een foto: dit deel van de weg van de rand van de zekere mat naar die van het object


def _edge_distance(m) -> np.ndarray:
    """Per pixel de afstand (px, met teken: positief binnen) tot de rand van het onderdeel in een foto. Tussen het
    objectmasker en de zekere mat ligt een strook zonder bewijs (~1-2 px); de rand ligt daarbinnen, op 0,7 van de
    rand van de zekere mat (afgesteld op gerenderde scans: op de rand van de zekere mat kwamen de diameters 0,3 mm te
    groot uit, in het midden van de strook 0,08 mm; route A legt de rand in zijn randfit op 0,8)."""
    from .freeform import signed_distance
    from .masks import ViewMasks
    sd_mat = signed_distance(m)  # positief buiten de zekere mat
    not_obj = ~m.fg
    sd_obj = signed_distance(ViewMasks(fg=m.fg, bg=not_obj, valid=m.valid, edge_bg=not_obj))  # positief in het object
    return ((1.0 - EDGE_MIX) * sd_mat + EDGE_MIX * sd_obj).astype(np.float32)


def refine_on_silhouettes(model: Turned, views, K: np.ndarray, R: np.ndarray, t_pf: np.ndarray,
                          log=None) -> Turned:
    """De diameters (en de plaats van de as) op de silhouetten in de foto's. Een cilinder raakt de kijkstralen vanuit
    een camera in twee punten, en daar ligt in die foto de rand tussen onderdeel en zekere mat. Per trap, per foto en
    op een paar plaatsen langs de trap moeten die raakpunten dus op die rand liggen: kleinste kwadraten (robuust) op de
    subpixel-afstand tot de rand (freeform.signed_distance). De mesh zelf is daar minder precies: waar de stereo meet,
    ligt hij een fractie binnen het oppervlak, waar alleen de silhouetten iets zeggen een fractie erbuiten.
    `R`, `t_pf`: het assenstelsel van het onderdeel (onderdeel = R · mat + t)."""
    from scipy.optimize import least_squares

    from .calib import project
    from .freeform import _sample_image
    a = R.T @ model.a  # in het matassenstelsel
    p = R.T @ (model.p - t_pf)
    e1, e2 = _basis(a)
    sds = [_edge_distance(m) for _, m in views]
    centers = [pose.center for pose, _ in views]
    samples = []  # (trap, t)
    for k in range(len(model.diameters)):
        lo, hi = model.stations[k], model.stations[k + 1]
        if hi - lo >= 2.0:
            samples += [(k, t) for t in np.linspace(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), 5)]
    if not samples:
        return model
    ks = np.array([k for k, _ in samples])
    ts = np.array([t for _, t in samples])

    def tangent_points(x, j):
        """De raakpunten (2 per monster) voor foto j, of None waar de camera binnen de cilinder zou staan."""
        off, r = x[:2], np.abs(x[2:])[ks]
        A = p + off[0] * e1 + off[1] * e2 + np.outer(ts, a)
        w = centers[j] - A
        w_perp = w - np.outer(w @ a, a)
        D = np.linalg.norm(w_perp, axis=1)
        ok = D > r * 1.05
        u = w_perp / np.maximum(D, 1e-9)[:, None]
        v = np.cross(a, u)
        phi = np.arccos(np.clip(r / np.maximum(D, 1e-9), -1.0, 1.0))
        P1 = A + (r * np.cos(phi))[:, None] * u + (r * np.sin(phi))[:, None] * v
        P2 = A + (r * np.cos(phi))[:, None] * u - (r * np.sin(phi))[:, None] * v
        return np.concatenate([P1, P2]), np.concatenate([ok, ok])

    def residuals(x, masks=None):
        out = []
        for j, (pose, _) in enumerate(views):
            P, ok = tangent_points(x, j)
            uv, _ = project(P, pose, K)
            d = _sample_image(sds[j], uv)
            if masks is not None:
                d = np.where(masks[j], d, 0.0)
            else:
                d = np.where(ok, d, 0.0)
            out.append(d)
        return np.concatenate(out)

    x0 = np.concatenate([[0.0, 0.0], np.asarray(model.diameters, float) / 2])
    # alleen raakpunten die nu al dicht bij een rand liggen, boven de mat (bij de mat is de rand onzeker), en zichtbaar
    masks = []
    for j in range(len(views)):
        P, ok = tangent_points(x0, j)
        uv, _ = project(P, views[j][0], K)
        d = _sample_image(sds[j], uv)
        masks.append(ok & (np.abs(d) < 3.0) & (P[:, 2] > 2.0))
    n = int(sum(m.sum() for m in masks))
    if n < 10 * len(model.diameters):
        return model
    sol = least_squares(lambda x: residuals(x, masks), x0, loss="soft_l1", f_scale=0.5, max_nfev=50)
    r_new = np.abs(sol.x[2:])
    # alleen een trap met genoeg raakpunten (een korte trap naast een grote kraag is in veel foto's verborgen)
    counts = np.zeros(len(model.diameters))
    for m in masks:
        np.add.at(counts, np.concatenate([ks, ks])[m], 1)
    diameters = [2 * float(r_new[k]) if counts[k] >= 20 else model.diameters[k] for k in range(len(model.diameters))]
    if any(abs(dn - do) > 1.0 for dn, do in zip(diameters, model.diameters)):
        return model  # te ver van de mesh: liever niet
    off = sol.x[:2]
    shift = R @ (off[0] * e1 + off[1] * e2)  # in het assenstelsel van het onderdeel
    if log is not None:
        log("draaideel: diameters op de silhouetten " + ", ".join(
            f"{do:.3f} → {dn:.3f}" for do, dn in zip(model.diameters, diameters))
            + f" ({n} raakpunten, as {np.linalg.norm(shift):.3f} mm verschoven)")
    return Turned(p=model.p + shift, a=model.a, stations=model.stations, diameters=diameters, chamfers=model.chamfers,
                  bore=model.bore, from_plane=model.from_plane, explained=model.explained, used=model.used,
                  unexplained=model.unexplained, notes=model.notes)


def profile_distance(t: np.ndarray, rho: np.ndarray, pts: list[tuple[float, float]], closed: bool) -> np.ndarray:
    """Afstand van de punten (t, rho) tot de lijn van het profiel. Zonder boring telt het stuk langs de as niet (dat
    is geen oppervlak)."""
    P = np.asarray(pts, float)
    segs = [(P[k], P[k + 1]) for k in range(len(P) - 1)]
    if closed:
        segs.append((P[-1], P[0]))
    X = np.column_stack([t, rho])
    best = np.full(len(X), np.inf)
    for p0, p1 in segs:
        d = p1 - p0
        L2 = float(d @ d)
        u = np.clip(((X - p0) @ d) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(X))
        best = np.minimum(best, np.linalg.norm(X - (p0 + u[:, None] * d), axis=1))
    return best


def surface_mesh(model: Turned, n_theta: int = 96) -> Mesh:
    """Het rondgedraaide profiel als gesloten mesh (assenstelsel van het onderdeel), naar buiten gericht."""
    pts = model.profile()
    P = np.asarray(pts + [pts[0]], float)  # gesloten: langs de as (zonder boring: lege driehoeken) of de boring
    e1, e2 = _basis(model.a)
    th = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    ring = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    V = (model.p + P[:, 0, None, None] * model.a + P[:, 1, None, None] * ring).reshape(-1, 3)
    F = []
    for i in range(len(P) - 1):
        for j in range(n_theta):
            a0, a1 = i * n_theta + j, i * n_theta + (j + 1) % n_theta
            b0, b1 = a0 + n_theta, a1 + n_theta
            F += [(a0, b1, b0), (a0, a1, b1)]
    return Mesh(V, np.asarray(F, np.int64))


# ----------------------------------------------------------------------------- maten, model en script

def u95_turned(kind: str, value: float, h: float, precise: bool = True) -> float:
    """Indicatieve U95 (mm) van een maat van een draaideel, naar de roosterafstand `h` (mm) van de mesh: een
    'diameter', een 'faas' of de 'plaats' van een grens vanaf de begin-kant (`precise`: beide grenzen komen uit een
    vlak). Scherper dan die van een losse vorm (primitives.u95): een diameter volgt uit alle punten van een trap samen,
    en de silhouetten zien de buitenkant van een rond onderdeel uit elke richting precies als rand. Op de gerenderde
    scans van v0.18 waren de fouten op een liggende as hooguit 0,07 mm."""
    if kind == "diameter":
        return 0.1 + 0.2 * h + 0.003 * value
    if kind == "faas":
        return 0.2 + 0.2 * h + 0.03 * value
    return 0.1 + 0.2 * h + 0.002 * value + (0.0 if precise else 0.5)


def measure(model: Turned, h: float, threshold: float = 0.8, imperial: bool = False) -> tuple[Turned, list[Snap]]:
    """Snapt de diameters, de plaats van de grenzen vanaf de begin-kant en de fazen. Geeft het gesnapte model en per
    maat een Snap (gemeten, U95, ontwerpwaarde, reden). De lengte per trap is het verschil van twee gesnapte
    grenzen."""
    snaps: list[Snap] = []

    def do(name: str, value: float, u: float, kind: str) -> Snap:
        cands = SNAP_CANDIDATES[kind](value, imperial) if kind != "faas" else SNAP_CANDIDATES[kind](value)
        s = snap(name, value, u / 2.0, cands, threshold=threshold)
        snaps.append(s)
        return s

    diam = [do(f"diameter {k + 1}", d, u95_turned("diameter", d, h), "diameter").value
            for k, d in enumerate(model.diameters)]
    stations = [0.0]
    for i in range(1, len(model.stations)):
        precise = model.from_plane[0] and model.from_plane[i]
        u = u95_turned("plaats", model.stations[i], h, precise)
        name = "totale lengte" if i == len(model.stations) - 1 else f"grens {i}"
        stations.append(do(name, model.stations[i], u, "plaats").value)
    chamfers = {}
    for i, (length, depth) in model.chamfers.items():
        where = "begin" if i == 0 else "eind" if i == len(model.stations) - 1 else f"grens {i}"
        angle = math.degrees(math.atan2(depth, length))
        if abs(angle - 45.0) < 10.0:  # een faas onder 45°: één maat
            c = do(f"faas {where}", 0.5 * (length + depth), u95_turned("faas", 0.5 * (length + depth), h),
                   "faas").value
            chamfers[i] = (c, c)
        else:
            lg = do(f"faas {where} lengte", length, u95_turned("faas", length, h), "faas").value
            dp = do(f"faas {where} diepte", depth, u95_turned("faas", depth, h), "faas").value
            chamfers[i] = (lg, dp)
    bore = model.bore
    if bore > 0:
        bore = do("boring diameter", bore, u95_turned("diameter", bore, h) + 0.2, "diameter").value
    out = Turned(p=model.p, a=model.a, stations=stations, diameters=diam, chamfers=chamfers, bore=bore,
                 from_plane=model.from_plane, explained=model.explained, used=model.used,
                 unexplained=model.unexplained, notes=model.notes)
    if any(out.stations[i + 1] <= out.stations[i] for i in range(len(out.stations) - 1)):
        return model, snaps  # snappen zou grenzen laten samenvallen: het ongesnapte model
    return out, snaps


def dimensions(model: Turned, snaps: list[Snap]) -> list[dict]:
    """De maten voor het rapport: per trap de diameter en de lengte, de totale lengte, fazen en de boring."""
    by = {s.name: s for s in snaps}
    out = []

    def row(name: str, measured: float, value: float, u: float, snapped: bool, reason: str) -> dict:
        return {"name": name, "measured": round(float(measured), 3), "value": round(float(value), 3),
                "u95": round(float(u), 3), "sigma": round(float(u) / 2, 4), "snapped": bool(snapped), "reason": reason}

    measured_b = [0.0] + [by[f"grens {i}"].measured if f"grens {i}" in by else by["totale lengte"].measured
                          for i in range(1, len(model.stations))]
    for k, d in enumerate(model.diameters):
        s = by[f"diameter {k + 1}"]
        out.append(row(s.name, s.measured, s.value, s.u95, s.snapped, f"trap {k + 1}: {s.reason}"))
        lo, hi = model.stations[k], model.stations[k + 1]
        names = [n for n in (f"grens {k}" if k > 0 else None,
                             f"grens {k + 1}" if k + 1 < len(model.stations) - 1 else "totale lengte") if n]
        snapped = all(by[n].snapped for n in names)
        u = math.hypot(*[by[n].u95 for n in names]) if len(names) > 1 else by[names[0]].u95
        out.append(row(f"lengte {k + 1}", measured_b[k + 1] - measured_b[k], hi - lo, u, snapped,
                       f"trap {k + 1}, van {_mm(lo)} tot {_mm(hi)} mm vanaf de begin-kant"))
    s = by["totale lengte"]
    out.append(row(s.name, s.measured, s.value, s.u95, s.snapped, s.reason))
    for s in snaps:
        if s.name.startswith(("faas", "boring")):
            out.append(row(s.name, s.measured, s.value, s.u95, s.snapped, s.reason))
    return out


def _mm(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def build(model: Turned):
    """Het CadQuery-solid: het profiel in het vlak door de as, rondgedraaid om de as."""
    import cadquery as cq
    n = _basis(model.a)[0]
    plane = cq.Plane(origin=tuple(map(float, model.p)), xDir=tuple(map(float, model.a)), normal=tuple(map(float, n)))
    return cq.Workplane(plane).polyline(model.profile()).close().revolve(360, (0, 0, 0), (1, 0, 0))


def _fmt(v: float) -> str:
    v = 0.0 if abs(v) < 5e-4 else float(v)
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return s if "." in s else s + ".0"


def script(model: Turned, snaps: list[Snap], meta: dict | None = None) -> str:
    """Leesbaar CadQuery-script met benoemde maten; levert hetzelfde model als build()."""
    meta = meta or {}
    by = {s.name: s for s in snaps}

    def note(name: str) -> str:
        s = by.get(name)
        return f"  # gemeten {s.measured:.3f} ± {s.u95:.3f} (U95) — {s.reason}" if s else ""

    m = len(model.diameters)
    lines = [
        '"""Cam-to-CAD — draaideel, parametrisch model (CadQuery).',
        "",
        f"Gegenereerd door camtocad {__version__} op {date.today().isoformat()}"
        + (f" uit scan '{''.join(c if c.isalnum() or c in ' .,()+-_' else '_' for c in str(meta['scan']))[:80]}'"
           if meta.get("scan") else "") + ".",
        "Eenheden: mm. Het profiel ligt langs de as: de begin-kant op 0, per trap een diameter, de grenzen vanaf de",
        "begin-kant. Per maat: ontwerpwaarde, met in het commentaar de gemeten waarde, U95 en de reden.",
        '"""',
        "import cadquery as cq",
        "",
        "# --- Maten ---",
    ]
    for k in range(m):
        lines.append(f"d{k + 1} = {_fmt(model.diameters[k])}{note(f'diameter {k + 1}')}")
    for i in range(1, len(model.stations) - 1):
        lines.append(f"grens{i} = {_fmt(model.stations[i])}{note(f'grens {i}')}")
    lines.append(f"lengte = {_fmt(model.length)}{note('totale lengte')}")
    fz = []
    for i, (length, depth) in sorted(model.chamfers.items()):
        where = "begin" if i == 0 else "eind" if i == len(model.stations) - 1 else f"grens {i}"
        var = "faas_" + where.replace(" ", "")
        if abs(length - depth) < 1e-9:
            lines.append(f"{var} = {_fmt(length)}{note(f'faas {where}')}  # onder 45°")
            fz.append(f"{i}: ({var}, {var})")
        else:
            lines.append(f"{var} = ({_fmt(length)}, {_fmt(depth)})  # lengte langs de as, diepte"
                         f"{note(f'faas {where} lengte').replace('  #', ';', 1)}")
            fz.append(f"{i}: {var}")
    lines.append(f"boring = {_fmt(model.bore)}{note('boring diameter') or '  # doorgaande boring (0: geen)'}")
    posities = "[0.0, " + "".join(f"grens{i}, " for i in range(1, len(model.stations) - 1)) + "lengte]"
    diameters = "[" + ", ".join(f"d{k + 1}" for k in range(m)) + "]"
    n = _basis(model.a)[0]
    helper = inspect.getsource(profiel_punten)
    lines += [
        "",
        "# De as, in het assenstelsel van het onderdeel (de mat op z = 0): door de begin-kant in 'as_punt'",
        "as_punt = (" + ", ".join(_fmt(v) for v in model.p) + ")",
        "as_richting = (" + ", ".join(_fmt(v) for v in model.a) + ")",
        "loodrecht = (" + ", ".join(_fmt(v) for v in n) + ")  # een richting loodrecht op de as (vlak van het profiel)",
        "",
        "",
        "# --- Bouwfunctie (identiek aan camtocad.turning) ---",
        helper.strip(),
        "",
        "",
        "# --- Model ---",
        f"profiel = profiel_punten({posities}, {diameters}, {{{', '.join(fz)}}}, boring)",
        "vlak = cq.Plane(origin=as_punt, xDir=as_richting, normal=loodrecht)",
        "model = cq.Workplane(vlak).polyline(profiel).close().revolve(360, (0, 0, 0), (1, 0, 0))",
        "",
        "",
        'if __name__ == "__main__":',
        '    cq.exporters.export(model, "model.step")',
        '    print("model.step geschreven")',
        "",
    ]
    return "\n".join(lines)
