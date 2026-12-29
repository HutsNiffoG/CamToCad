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
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np

from . import __version__
from .extrusion import _arc, profiel_met_afrondingen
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
                     r"( lengte| diepte)?|dwarsgat \d+ (Ø|plaats)|(holle )?afronding (begin|eind|grens \d+))$")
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
    from_plane: list[bool] = field(default_factory=list)  # per grens: precies (een vlak, of de silhouetten) of geschat
    explained: float = 0.0
    used: list[str] = field(default_factory=list)  # de vormen die in het model zitten
    unexplained: list[str] = field(default_factory=list)  # betrouwbare vormen die het model niet verklaart
    notes: list[str] = field(default_factory=list)
    source: str = "stereo"  # "stereo": uit de vormen in de mesh; "silhouetten": zonder stereo, op de silhouetten (v0.20)
    cross_holes: list = field(default_factory=list)  # dwarsgaten (v0.25): extrusion.Hole, door de as
    rounds: dict[int, float] = field(default_factory=dict)  # (v0.28) per grens een ronde hoek op de grootste trap
    fillets: dict[int, float] = field(default_factory=dict)  # (v0.28) per grens een holle afronding in de binnenhoek

    @property
    def length(self) -> float:
        return self.stations[-1]

    def profile(self, n_arc: int = 8) -> list[tuple[float, float]]:
        """Het profiel als punten, met een afronding als n_arc stukjes boog."""
        start, stukken = self.pieces()
        pts = [start]
        for st in stukken:
            pts += [st[1]] if st[0] == "lijn" else _arc(pts[-1], st[1], st[2], n_arc)
        return pts[:-1]  # het laatste stuk komt terug bij het begin

    def pieces(self):
        return profiel_stukken(self.stations, self.diameters, self.chamfers, self.rounds, self.fillets, self.bore)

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


def profiel_stukken(posities, diameters, fazen=None, rondingen=None, holle=None, boring=0.0):
    """Het profiel met afrondingen (v0.28): per grens een ronde hoek op de grootste trap (rondingen: {grens: straal})
    en een holle afronding in de binnenhoek bij de kleinste trap (holle: {grens: straal}). Geeft het beginpunt en de
    stukken daarna: ("lijn", eindpunt) of ("boog", een punt halverwege, eindpunt)."""
    punten = profiel_punten(posities, diameters, fazen, boring)
    stralen = {}
    for i, x in enumerate(posities):
        links = diameters[i - 1] / 2.0 if i > 0 else boring / 2.0
        rechts = diameters[i] / 2.0 if i < len(diameters) else boring / 2.0
        for r, straal in ((max(links, rechts), (rondingen or {}).get(i, 0.0)),
                          (min(links, rechts), (holle or {}).get(i, 0.0))):
            if straal > 0 and (x, r) in punten:
                stralen[punten.index((x, r))] = straal
    return profiel_met_afrondingen(punten, stralen)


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


ROUND_KAPPA = 0.95  # (v0.28) een ronde hoek: de kromming in het midden, maal de straal, minstens zoveel (een boog: 1)


def _mid_curvature(t: np.ndarray, rho: np.ndarray, b: float, r_cyl: float, sign: int, size: float) -> float:
    """(v0.28) De kromming (1/mm) in het midden van een buitenhoek: een parabool door de punten langs de diagonaal,
    tussen een kwart en driekwart van de hoek. Een faas is daar recht en een afronding met straal R krom (1/R); de
    mesh rondt de twee randen van een faas af, waardoor een boog op de hele hoek bijna even goed past, maar het midden
    blijft vlakker (κ·R bij de fazen van de stresstest 0,42-0,77, bij een ronde hoek 1,19)."""
    x = ((t - b) * sign + (rho - r_cyl)) / math.sqrt(2)
    y = (-(t - b) * sign + (rho - r_cyl)) / math.sqrt(2)
    mid = np.abs(x) < 0.25 * size * math.sqrt(2)
    if mid.sum() < 12:
        return 0.0
    return float(-2.0 * np.polyfit(x[mid], y[mid], 2)[0])


def _corner_arc(t: np.ndarray, rho: np.ndarray, w: np.ndarray, b: float, r_cyl: float, sign: int,
                convex: bool) -> tuple[float, float] | None:
    """(v0.28) Een afronding tussen het grensvlak t = b en de cilinder rho = r_cyl (`sign`: van het vlak naar de
    cilinder): een kwartboog die beide raakt, met het midden in het materiaal (bol: een ronde hoek) of erbuiten (hol:
    een binnenhoek). Kleinste kwadraten op de straal, robuust in twee rondes zoals `_cone`: (straal, rms) of None."""
    from scipy.optimize import least_squares
    if len(t) < 12:
        return None
    keep = np.ones(len(t), bool)
    R = max(float(np.ptp(t)), 0.5)
    for _ in range(2):
        tk, rk, sw = t[keep], rho[keep], np.sqrt(w[keep] / w[keep].mean())

        def res(x, tk=tk, rk=rk, sw=sw):
            return (np.hypot(tk - (b + sign * x[0]), rk - (r_cyl - x[0] if convex else r_cyl + x[0])) - x[0]) * sw

        R = float(least_squares(res, [R], bounds=([0.2], [100.0])).x[0])
        r = np.hypot(t - (b + sign * R), rho - (r_cyl - R if convex else r_cyl + R)) - R
        keep = np.abs(r) < max(3 * np.sqrt(np.average(r[keep] ** 2, weights=w[keep])), 0.1)
        if keep.sum() < 12:
            return None
    return R, float(np.sqrt(np.average(r[keep] ** 2, weights=w[keep])))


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

    # fazen: tussen een grensvlak en het eind van de grootste trap ernaast een rechte kegel. Aan de begin- en eindkant,
    # en (v0.27) op de buitenhoek van een schouder met een vlak, dan ondieper dan de schouder hoog is. (v0.28) Of een
    # ronde hoek (een kwartboog), als die beter past; en bij een schouder een holle afronding in de binnenhoek
    rounds: dict[int, float] = {}
    fillets: dict[int, float] = {}
    for i in range(len(b)):
        if i in chamfers or (0 < i < len(b) - 1 and not from_plane[i]):
            continue  # een kegel tussen twee trappen, of een grens zonder vlak
        left = steps[i - 1]["r"] if i > 0 else 0.0
        right = steps[i]["r"] if i < len(steps) else 0.0
        st, sign = (steps[i], 1) if right > left else (steps[i - 1], -1)
        floor = min(left, right)  # de straal van de kleine trap ernaast (aan een uiteinde 0)
        edge = st["lo"] if sign > 0 else st["hi"]
        gap = (edge - b[i]) * sign
        if gap >= min_chamfer:
            dt = (t_all - b[i]) * sign  # vanaf het grensvlak, naar de trap toe (niet het vlak zelf)
            sel = measured & (dt > 0.2) & (dt < gap) & (rho_all < st["r"] + 0.3) & (
                rho_all > max(floor, st["r"] - gap - 1.0))
            best = None  # (rms, faas of straal)
            cone = _cone(t_all[sel], rho_all[sel], W[sel], min_chamfer)
            if cone is not None and cone[2] <= CONE_RMS_MM and cone[1] * sign > 0.2:
                r_face = cone[0] + cone[1] * b[i]
                t_full = (st["r"] - cone[0]) / cone[1]
                length, depth = abs(t_full - b[i]), st["r"] - r_face
                if length >= min_chamfer and depth >= min_chamfer and depth < st["r"] - floor:
                    best = (cone[2], (float(length), float(depth)))
            arc = _corner_arc(t_all[sel], rho_all[sel], W[sel], b[i], st["r"], sign, convex=True)
            if arc is not None and arc[1] <= CONE_RMS_MM and min_chamfer <= arc[0] < st["r"] - floor and \
                    _mid_curvature(t_all[sel], rho_all[sel], b[i], st["r"], sign, arc[0]) * arc[0] >= ROUND_KAPPA:
                best = (arc[1], arc[0])
            if best is not None:
                if isinstance(best[1], tuple):
                    chamfers[i] = best[1]
                else:
                    rounds[i] = best[1]
        if 0 < i < len(b) - 1:  # de binnenhoek: tussen het vlak en het eind van de kleine trap een holle boog
            sm, s_sign = (steps[i], 1) if right < left else (steps[i - 1], -1)
            edge_s = sm["lo"] if s_sign > 0 else sm["hi"]
            gap_s = (edge_s - b[i]) * s_sign
            if gap_s >= min_chamfer:
                dt_s = (t_all - b[i]) * s_sign
                sel = measured & (dt_s > 0.2) & (dt_s < gap_s) & (rho_all > sm["r"] - 0.3) & (
                    rho_all < sm["r"] + gap_s + 1.0)
                arc = _corner_arc(t_all[sel], rho_all[sel], W[sel], b[i], sm["r"], s_sign, convex=False)
                if arc is not None and arc[1] <= CONE_RMS_MM and min_chamfer <= arc[0] < max(left, right) - sm["r"]:
                    fillets[i] = arc[0]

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
                   chamfers=chamfers, bore=bore, from_plane=from_plane, used=used, notes=notes, rounds=rounds,
                   fillets=fillets)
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


class Silhouettes:
    """De foto's om een draaideel op te fitten: per foto de pose, de afstand tot de rand (`_edge_distance`) en het
    middelpunt van de camera. Rekent in het matassenstelsel; `R`, `t_pf` zetten het assenstelsel van het onderdeel
    (onderdeel = R · mat + t) om."""

    def __init__(self, views, K: np.ndarray, R: np.ndarray, t_pf: np.ndarray):
        self.poses = [pose for pose, _ in views]
        self.sds = [_edge_distance(m) for _, m in views]
        self.centers = [pose.center for pose in self.poses]
        self.K, self.R, self.t_pf = K, R, t_pf

    def to_mat(self, p: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.R.T @ (p - self.t_pf), self.R.T @ a

    def to_part(self, p: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.R @ p + self.t_pf, self.R @ a

    def tangent(self, j: int, p: np.ndarray, a: np.ndarray, ts: np.ndarray, rs: np.ndarray):
        """De twee raakpunten (per monster t, straal r) van de kijkstralen uit camera j aan de cilinder om de as
        (matassenstelsel), en of ze bestaan (de camera staat buiten de cilinder)."""
        A = p + np.outer(ts, a)
        w = self.centers[j] - A
        w_perp = w - np.outer(w @ a, a)
        D = np.linalg.norm(w_perp, axis=1)
        ok = D > rs * 1.05
        u = w_perp / np.maximum(D, 1e-9)[:, None]
        v = np.cross(a, u)
        phi = np.arccos(np.clip(rs / np.maximum(D, 1e-9), -1.0, 1.0))
        c, sn = (rs * np.cos(phi))[:, None], (rs * np.sin(phi))[:, None]
        return np.concatenate([A + c * u + sn * v, A + c * u - sn * v]), np.concatenate([ok, ok])

    def distance(self, j: int, P: np.ndarray) -> np.ndarray:
        """De afstand (px, positief binnen) van de punten tot de rand in foto j."""
        from .calib import project
        from .freeform import _sample_image
        uv, _ = project(P, self.poses[j], self.K)
        return _sample_image(self.sds[j], uv)

    def contour(self, j: int, p: np.ndarray, a: np.ndarray, ts: np.ndarray, rs: np.ndarray, nts: np.ndarray,
                nrs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(v0.28) Waar de kijkstralen uit camera j een omwentelingsvlak raken: per monster (t, straal en de normaal
        naar buiten in het profiel, langs de as n_t en van de as af n_r) de twee punten op zijn randcirkel waar de
        normaal loodrecht op de kijkstraal staat; voor een cilinder (n_t = 0) dezelfde als `tangent`. Matassenstelsel;
        en of ze bestaan."""
        w = self.centers[j] - p
        wa = float(w @ a)
        w_perp = w - wa * a
        D = float(np.linalg.norm(w_perp))
        u = w_perp / D
        v = np.cross(a, u)
        c = (rs + nts * (ts - wa) / nrs) / D
        ok = np.abs(c) < 0.999
        phi = np.arccos(np.clip(c, -1.0, 1.0))
        A = p + np.outer(ts, a)
        pts = [A + rs[:, None] * (np.cos(phi)[:, None] * u + s_ * np.sin(phi)[:, None] * v) for s_ in (1.0, -1.0)]
        return np.concatenate(pts), np.concatenate([ok, ok])

    def side_on(self, j: int, p: np.ndarray, a: np.ndarray, min_deg: float = 50.0) -> bool:
        """Kijkt camera j van opzij naar de as (de kijkrichting minstens `min_deg` van de as)?"""
        w = _unit(self.centers[j] - p)
        return abs(float(w @ a)) < math.cos(math.radians(min_deg))


def refine_on_silhouettes(model: Turned, sil: Silhouettes, free_direction: bool = False, gate_px: float = 3.0,
                          max_change: float = 1.0, log=None) -> Turned:
    """De diameters (en de plaats van de as) op de silhouetten in de foto's. Een cilinder raakt de kijkstralen vanuit
    een camera in twee punten, en daar ligt in die foto de rand tussen onderdeel en zekere mat. Per trap, per foto en
    op een paar plaatsen langs de trap moeten die raakpunten dus op die rand liggen: kleinste kwadraten (robuust) op de
    subpixel-afstand tot de rand. De mesh zelf is daar minder precies: waar de stereo meet, ligt hij een fractie binnen
    het oppervlak, waar alleen de silhouetten iets zeggen een fractie erbuiten. `free_direction`: ook de richting van
    de as (een liggende as die op twee diameters rust, ligt een fractie scheef)."""
    from scipy.optimize import least_squares
    p, a = sil.to_mat(model.p, model.a)
    e1, e2 = _basis(a)
    samples = []  # (trap, t)
    for k in range(len(model.diameters)):
        lo, hi = model.stations[k], model.stations[k + 1]
        if hi - lo >= 2.0:
            samples += [(k, t) for t in np.linspace(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), 5)]
    if not samples:
        return model
    ks = np.array([k for k, _ in samples])
    ts = np.array([t for _, t in samples])
    k0 = 4 if free_direction else 2

    def axis(x):
        aa = _unit(a + x[2] * e1 + x[3] * e2) if free_direction else a
        return p + x[0] * e1 + x[1] * e2, aa

    def residuals(x, masks):
        pp, aa = axis(x)
        r = np.abs(x[k0:])[ks]
        return np.concatenate([np.where(masks[j], sil.distance(j, sil.tangent(j, pp, aa, ts, r)[0]), 0.0)
                               for j in range(len(sil.poses))])

    x0 = np.concatenate([np.zeros(k0), np.asarray(model.diameters, float) / 2])
    # alleen raakpunten die nu al dicht bij een rand liggen, boven de mat (bij de mat is de rand onzeker), en zichtbaar
    masks = []
    for j in range(len(sil.poses)):
        P, ok = sil.tangent(j, p, a, ts, (x0[k0:])[ks])
        masks.append(ok & (np.abs(sil.distance(j, P)) < gate_px) & (P[:, 2] > 2.0))
    n = int(sum(m.sum() for m in masks))
    if n < 10 * len(model.diameters):
        return model
    sol = least_squares(lambda x: residuals(x, masks), x0, loss="soft_l1", f_scale=0.5, max_nfev=60)
    r_new = np.abs(sol.x[k0:])
    # alleen een trap met genoeg raakpunten (een korte trap naast een grote kraag is in veel foto's verborgen)
    counts = np.zeros(len(model.diameters))
    for m in masks:
        np.add.at(counts, np.concatenate([ks, ks])[m], 1)
    diameters = [2 * float(r_new[k]) if counts[k] >= 20 else model.diameters[k] for k in range(len(model.diameters))]
    if any(abs(dn - do) > max_change for dn, do in zip(diameters, model.diameters)):
        return model  # te ver van het begin: liever niet
    pp, aa = axis(sol.x)
    # de begin-kant blijft op dezelfde plaats langs de as
    pp = pp + float((p - pp) @ aa) * aa
    p_part, a_part = sil.to_part(pp, aa)
    if log is not None:
        log("draaideel: diameters op de silhouetten " + ", ".join(
            f"{do:.3f} → {dn:.3f}" for do, dn in zip(model.diameters, diameters))
            + f" ({n} raakpunten, as {np.linalg.norm(p_part - model.p):.3f} mm verschoven)")
    return Turned(p=p_part, a=a_part, stations=model.stations, diameters=diameters, chamfers=model.chamfers,
                  rounds=model.rounds, fillets=model.fillets,
                  bore=model.bore, from_plane=model.from_plane, explained=model.explained, used=model.used,
                  unexplained=model.unexplained, notes=model.notes, source=model.source)


def _inside_convex(Q: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Liggen de punten Q binnen een convexe veelhoek (hoekpunten op volgorde)?"""
    d = np.roll(poly, -1, axis=0) - poly
    cross = d[:, 0] * (Q[:, None, 1] - poly[:, 1]) - d[:, 1] * (Q[:, None, 0] - poly[:, 0])
    return np.all(cross >= 0, axis=1) | np.all(cross <= 0, axis=1)


RING_N = 72  # punten per randcirkel (de koorde ligt hooguit 0,014 mm binnen een cirkel van Ø 30)


def _ring(a: np.ndarray) -> np.ndarray:
    e1, e2 = _basis(a)
    th = np.linspace(0.0, 2 * np.pi, RING_N, endpoint=False)
    return np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2


def _outline(sil: Silhouettes, pose, p: np.ndarray, a: np.ndarray, ring: np.ndarray, rings, step_px: float = 0.5):
    """De projectie van een convex stuk draaideel (randcirkels (t, r) om de as door p in de richting a, in het
    matassenstelsel) in een foto: de omhullende (hoekpunten), en langs de omtrek om de halve pixel de punten in de
    foto met hun plaats in 3D. None als het stuk (deels) achter de camera ligt."""
    from scipy.spatial import ConvexHull

    from .calib import project
    P3 = np.concatenate([p + t * a + r * ring for t, r in rings])
    uv, z = project(P3, pose, sil.K)
    if not np.all(z > 0):
        return None
    hv = ConvexHull(uv).vertices
    A2, A3 = uv[hv], P3[hv]
    B2, B3 = np.roll(A2, -1, axis=0), np.roll(A3, -1, axis=0)
    n = np.maximum(1, np.ceil(np.linalg.norm(B2 - A2, axis=1) / step_px).astype(int))
    e = np.repeat(np.arange(len(hv)), n)
    f = ((np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n))[:, None]
    return A2, A2[e] + f * (B2 - A2)[e], A3[e] + f * (B3 - A3)[e]


def _step_rings(stations, radii, chamfers, k: int) -> list[tuple[float, float]]:
    """De randcirkels (t, r) van trap k als convex stuk: een cilinder, met een faas op de hoek van de grootste trap."""
    t0, t1, r = stations[k], stations[k + 1], radii[k]
    c0 = chamfers.get(k, (0.0, 0.0)) if k == 0 or r > radii[k - 1] else (0.0, 0.0)
    c1 = chamfers.get(k + 1, (0.0, 0.0)) if k + 1 == len(radii) or r > radii[k + 1] else (0.0, 0.0)
    rings = [(t0, r - c0[1]), (t0 + c0[0], r)] if c0[0] > 0 else [(t0, r)]
    return rings + ([(t1 - c1[0], r), (t1, r - c1[1])] if c1[0] > 0 else [(t1, r)])


def _corner_profile(kind: str, b: float, r_cyl: float, sign: int, size: float, n: int = 8):
    """(v0.28) Punten (t, straal) met de normaal naar buiten (n_t, n_r) op een faas onder 45°, een ronde hoek of een
    holle afronding bij de grens t = b, naast de cilinder met straal r_cyl (`sign`: van het vlak naar die cilinder).
    Zonder de uiteinden: daar raakt de vorm het vlak, en daar raakt geen kijkstraal."""
    f = np.linspace(0.15, 0.85, n)
    if kind == "faas":
        return b + sign * size * f, r_cyl - size * (1 - f), np.full(n, -sign / math.sqrt(2)), np.full(n, 1 / math.sqrt(2))
    al = f * math.pi / 2
    dt, dr = -sign * np.cos(al), (np.sin(al) if kind == "rond" else -np.sin(al))
    tc, rc = b + sign * size, (r_cyl - size if kind == "rond" else r_cyl + size)
    return tc + size * dt, rc + size * dr, (dt if kind == "rond" else -dt), (dr if kind == "rond" else -dr)


FILLET_ROUNDS = 6  # (v0.28) punten kiezen op de rand van het eigen silhouet en fitten, tot de straal stilstaat


def refine_corners(model: Turned, sil: Silhouettes, gate_px: float = 3.0, log=None) -> Turned:
    """(v0.28) De grootte van de fazen, ronde hoeken en holle afrondingen op de silhouetten. De mesh rondt elke hoek
    wat af, en dan komt een faas of afronding te groot uit. In de foto's ligt een hoek van een draaideel van opzij
    op de rand: per vorm de punten waar de kijkstralen hem raken (`Silhouettes.contour`) op de gemeten rand, kleinste
    kwadraten (robuust) op zijn grootte. Welke vorm (faas of ronde hoek) zegt de mesh (`_mid_curvature`): op de
    silhouetten verschillen ze maar een paar tiende pixel, minder dan de ruis bij een hoek."""
    from scipy.optimize import least_squares
    p, a = sil.to_mat(model.p, model.a)
    radii = [d / 2 for d in model.diameters]
    chamfers, rounds, fillets = dict(model.chamfers), dict(model.rounds), dict(model.fillets)

    def fit(kind, b, r_cyl, sign, size0, hi, own=None):
        """De grootte op de silhouetten, of None. `own`: per foto de afstand tot de rand van het eigen silhouet van
        het model; dan alleen punten op die rand (een holle hoek ligt in de meeste foto's achter de trap ernaast)"""
        from .calib import project
        from .freeform import _sample_image

        def contours(size):
            t, rho, nt, nr = _corner_profile(kind, b, r_cyl, sign, size)
            return [sil.contour(j, p, a, t, rho, nt, nr) for j in range(len(sil.poses))]

        sets = []
        for j, (P, ok) in enumerate(contours(size0)):
            near = (np.abs(_sample_image(own[j], project(P, sil.poses[j], sil.K)[0])) < 0.5 if own is not None
                    else np.abs(sil.distance(j, P)) < gate_px)
            sets.append(ok & (P[:, 2] > 2.0) & near)
        if sum(int(m.sum()) for m in sets) < 20:
            return None

        def res(x):
            return np.concatenate([np.where(sets[j] & ok, sil.distance(j, P), 0.0)
                                   for j, (P, ok) in enumerate(contours(float(x[0])))])

        sol = least_squares(res, [min(max(size0, 0.3), hi - 0.01)], bounds=([0.2], [hi]), loss="soft_l1", f_scale=0.5)
        return float(sol.x[0])

    def own_edges(m):
        """Per foto de afstand (px) tot de rand van het silhouet van model m."""
        from .freeform import Mesh, signed_distance, silhouette
        from .masks import ViewMasks
        mesh = surface_mesh(m)
        mesh = Mesh((mesh.V - sil.t_pf) @ sil.R, mesh.F)
        out = []
        for j, pose in enumerate(sil.poses):
            mask = silhouette(mesh, pose, sil.K, (sil.sds[j].shape[1], sil.sds[j].shape[0]))
            out.append(signed_distance(ViewMasks(fg=mask, bg=~mask, valid=np.ones_like(mask), edge_bg=~mask)))
        return out

    changes = []
    for i in sorted(set(chamfers) | set(rounds) | set(fillets)):
        left = radii[i - 1] if i > 0 else 0.0
        right = radii[i] if i < len(radii) else 0.0
        big, sign = (right, 1) if right > left else (left, -1)
        b, floor = model.stations[i], min(left, right)
        where = "begin" if i == 0 else "eind" if i == len(model.stations) - 1 else f"grens {i}"
        c0 = chamfers.get(i)
        if c0 is not None and abs(math.degrees(math.atan2(c0[1], c0[0])) - 45.0) < 10.0:  # onder 45°, zoals bij de maten
            size = fit("faas", b, big, sign, 0.5 * (c0[0] + c0[1]), big - floor - 0.05)
            if size is not None:
                chamfers[i] = (size, size)
                changes.append(f"{where} faas {c0[0]:.3f} → {size:.3f}")
        if i in rounds:
            size = fit("rond", b, big, sign, rounds[i], big - floor - 0.05)
            if size is not None:
                changes.append(f"{where} R {rounds[i]:.3f} → {size:.3f}")
                rounds[i] = size
        if i in fillets:  # de binnenhoek, aan de kant van de kleine trap: tot de straal stilstaat, want welke punten
            r0 = fillets[i]  # op de rand van het eigen silhouet liggen, hangt van de straal af
            for _ in range(FILLET_ROUNDS):
                size = fit("hol", b, floor, -sign, fillets[i], big - floor - 0.05,
                           own=own_edges(replace(model, chamfers=chamfers, rounds=rounds, fillets=fillets)))
                if size is None:
                    break
                step, fillets[i] = abs(size - fillets[i]), size
                if step < 0.005:
                    break
            if fillets[i] != r0:
                changes.append(f"{where} hol R {r0:.3f} → {fillets[i]:.3f}")
    if log is not None and changes:
        log("draaideel: hoeken op de silhouetten: " + ", ".join(changes))
    return replace(model, chamfers=chamfers, rounds=rounds, fillets=fillets)


def outline_fit(model: Turned, sil: Silhouettes, clip: float = 4.5) -> tuple[float, float]:
    """Hoe goed de omtrek van het model in de foto's op de rand ligt: langs de omtrek van alle trappen samen (om de
    halve pixel, meer dan 2 mm boven de mat) de gemeten afstand tot de rand. Geeft de rms (px, afgekapt) en het deel
    binnen 1 px. Scherper dan de silhouet-IoU: een getrapt profiel om een gebogen vorm (een koepel) past in de IoU
    bijna even goed als de mesh, maar de hoeken van de trappen liggen pixels naast de rand."""
    from .freeform import _sample_image
    p, a = sil.to_mat(model.p, model.a)
    ring = _ring(a)
    radii = [d / 2 for d in model.diameters]
    vals = []
    for j, pose in enumerate(sil.poses):
        pieces = [_outline(sil, pose, p, a, ring, _step_rings(model.stations, radii, model.chamfers, k))
                  for k in range(len(radii))]
        pieces = [o for o in pieces if o is not None]
        for k, (_, q2, q3) in enumerate(pieces):
            keep = q3[:, 2] > 2.0
            for m, other in enumerate(pieces):
                if m != k:
                    keep &= ~_inside_convex(q2, other[0])
            d = _sample_image(sil.sds[j], q2[keep])
            vals.append(d[np.abs(d) < 1e3])
    d = np.clip(np.concatenate(vals), -clip, clip) if vals else np.zeros(0)
    if not len(d):
        return float("nan"), 0.0
    return float(np.sqrt(np.mean(d * d))), float(np.mean(np.abs(d) < 1.0))


END_CHAMFERS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)  # fazen onder 45° die aan een uiteinde (v0.27: en op een schouder)
# geprobeerd worden (mm)
SHOULDER_GAIN = 0.5  # v0.27: een faas op een schouder moet de som minstens zo ver omlaag brengen. Daar verdwijnt een deel
# van de omtrek achter de trap ernaast, en een faas met een verschoven grens past dan bijna even goed (de voet van een
# staand draaideel zonder faas: 520 tegen 529); een echte faas van 1,5 mm op een kraag: 298 tegen 12 635


def refine_stations(model: Turned, sil: Silhouettes, window: float = 2.5, fixed_start: bool = False,
                    log=None) -> Turned:
    """De grenzen (schouders en uiteinden) op de silhouetten, één voor één. Elke trap is een convex stuk (een
    cilinder, eventueel met een faas onder 45° op een hoek); zijn projectie in een foto is de convexe omhullende
    van zijn geprojecteerde randcirkels, en de omtrek van het model is die van alle trappen samen (de twee trappen aan
    de grens schuiven mee, de rest ligt vast). Op die omtrek moet in elke foto de rand liggen: per kandidaat-grens (en
    faas) de som van de gemeten afstanden tot de rand in kwadraat (afgekapt op 4,5 px), langs de omtrek om de halve
    pixel, binnen het venster om de grens en boven de mat. Het meeste zegt de achterste boog van de rand van de
    grootste trap (die schuift mee met de grens); de raakpunten langs de trap zelf veel minder (de rand van een ellips
    loopt daar evenwijdig aan de as). `fixed_start`: de begin-kant ligt vast (de onderkant van een staand draaideel,
    op de mat)."""
    from .freeform import _sample_image
    p, a = sil.to_mat(model.p, model.a)
    ring = _ring(a)
    lying = abs(float(a[2])) < 0.5
    st = list(model.stations)
    radii = [d / 2 for d in model.diameters]
    chamfers = dict(model.chamfers)
    clip = 4.5
    moved = []

    def outline(pose, rings):
        return _outline(sil, pose, p, a, ring, rings)

    def step_rings(k):
        return _step_rings(st, radii, chamfers, k)

    def others(i):
        """Per foto de projecties van de trappen die niet aan grens i liggen (die liggen vast tijdens de zoektocht):
        een punt van de omtrek dat daarbinnen valt, ligt niet op de omtrek van het onderdeel (van boven ligt een pen
        binnen het silhouet van zijn voet)."""
        out = []
        for pose in sil.poses:
            polys = []
            for k in range(len(radii)):
                if k not in (i - 1, i):
                    o = outline(pose, step_rings(k))
                    if o is not None:
                        polys.append(o[0])
            out.append(polys)
        return out

    def cost_grid(cands, sizes, big, small, sgn, t_big, t_small, lo, hi, fixed, every=1):
        cost = np.zeros((len(sizes), len(cands)))
        for j in range(0, len(sil.poses), every):
            pose = sil.poses[j]
            for k, tc in enumerate(cands):
                o_small = outline(pose, [(tc, small), (t_small, small)]) if small > 0 else None
                for ci, c in enumerate(sizes):
                    o_big = outline(pose, [(t_big, big), (tc - sgn * c, big)] + ([(tc, big - c)] if c > 0 else []))
                    if o_big is None:
                        continue
                    q2, q3 = o_big[1], o_big[2]
                    if o_small is not None:  # de omtrek van de twee samen
                        keep = ~_inside_convex(q2, o_small[0])
                        keep_s = ~_inside_convex(o_small[1], o_big[0])
                        q2 = np.concatenate([q2[keep], o_small[1][keep_s]])
                        q3 = np.concatenate([q3[keep], o_small[2][keep_s]])
                    for poly in fixed[j]:  # en van de rest van het onderdeel
                        keep = ~_inside_convex(q2, poly)
                        q2, q3 = q2[keep], q3[keep]
                    tq = (q3 - p) @ a
                    m = _sample_image(sil.sds[j], q2[(q3[:, 2] > 2.0) & (tq > lo) & (tq < hi)])
                    m = np.clip(m[np.abs(m) < 1e3], -clip, clip)
                    cost[ci, k] += float((m * m).sum())
        return cost

    for i in range(len(st)):
        if i == 0 and fixed_start:
            continue
        left = radii[i - 1] if i > 0 else 0.0
        right = radii[i] if i < len(radii) else 0.0
        big, small = max(left, right), min(left, right)
        sgn = 1.0 if left > right else -1.0  # van de grote trap naar de grens
        # de andere grens van de grote en van de kleine trap
        t_big = st[i - 1] if sgn > 0 else st[i + 1]
        t_small = (st[i + 1] if sgn > 0 else st[i - 1]) if small > 0 else 0.0
        # een faas op de hoek van de grote trap: aan een uiteinde, en (v0.27) op een schouder, ondieper dan die hoog is.
        # Op een schouder alleen bij een liggend draaideel: daar kijken de foto's van opzij langs de hoek; bij een staand
        # vult de omhullende de binnenhoek boven een voet op, en een faas op die voet is precies zo'n opvulling
        sizes = [0.0] + [c for c in END_CHAMFERS if c < 0.6 * big and (small == 0.0 or (lying and c < big - small - 0.5))]
        c0 = chamfers.get(i, (0.0, 0.0))[0]
        if window < 2.0:  # een tweede ronde: alleen fazen dicht bij die uit de eerste
            sizes = [c for c in sizes if abs(c - c0) <= 0.5 + 1e-9]
        # (v0.27) een schouder zonder faas: eerst de plaats zonder faas (het venster schuift tot het minimum erin ligt),
        # dan de fazen in het venster daaromheen; anders vond een faas met een verschoven grens binnen het venster de
        # rand van de trap net zo goed als de goede plaats erbuiten
        shoulder = small > 0 and c0 == 0.0 and len(sizes) > 1
        t_new, ci = st[i], None
        fixed = others(i)

        def span(t, i=i):
            return (t - min(window, 0.45 * (t - st[i - 1])) if i > 0 else t - window,
                    t + min(window, 0.45 * (st[i + 1] - t)) if i + 1 < len(st) else t + window)

        first = [0.0] if shoulder else sizes
        for _ in range(4):  # ligt het minimum op de rand van het venster, dan het venster daarheen en opnieuw
            lo, hi = span(t_new)
            grid = np.arange(lo + 0.3, hi - 0.3 + 1e-9, 0.2)
            if len(grid) < 3:
                break
            cost = cost_grid(grid, first, big, small, sgn, t_big, t_small, lo, hi, fixed, every=2)  # grof
            if not np.any(cost > 0):
                break
            ci, k = np.unravel_index(int(np.argmin(cost)), cost.shape)
            t_new = float(grid[k])
            if 0 < k < len(grid) - 1:
                break
        if ci is None:
            continue
        lo, hi = span(t_new)
        if shoulder:
            grid = np.arange(lo + 0.3, hi - 0.3 + 1e-9, 0.2)
            cost = cost_grid(grid, sizes, big, small, sgn, t_big, t_small, lo, hi, fixed, every=2)
            ci, k = np.unravel_index(int(np.argmin(cost)), cost.shape)
            if ci > 0 and cost[ci, k] > SHOULDER_GAIN * cost[0].min():
                ci, k = 0, int(np.argmin(cost[0]))
            t_new = float(grid[k])
            lo, hi = span(t_new)
        for step in (0.05, 0.01):  # grof naar fijn
            grid = t_new + step * np.arange(-4, 5)
            cost_f = cost_grid(grid, [sizes[ci]], big, small, sgn, t_big, t_small, lo, hi, fixed)[0]
            t_new = float(grid[int(np.argmin(cost_f))])
        moved.append((i, st[i], t_new))
        st[i] = t_new
        if sizes[ci] > 0:
            chamfers[i] = (float(sizes[ci]), float(sizes[ci]))
        else:
            chamfers.pop(i, None)
    if any(st[k + 1] - st[k] < 0.5 for k in range(len(st) - 1)):
        return model
    t0 = st[0]
    p_new = model.p + t0 * model.a
    precise = list(model.from_plane) or [False] * len(st)
    for i, _, _ in moved:  # een grens op de silhouetten is even precies als een uit een vlak
        precise[i] = True
    if fixed_start:  # en de onderkant op de mat ook
        precise[0] = True
    if log is not None and moved:
        log("draaideel: grenzen op de silhouetten " + ", ".join(f"{a_:.2f} → {b_:.2f}" for _, a_, b_ in moved)
            + "".join(f"; faas {c[0]:g} mm aan {'het begin' if i == 0 else 'het eind' if i == len(st) - 1 else f'grens {i}'}"
                      for i, c in sorted(chamfers.items())))
    return Turned(p=p_new, a=model.a, stations=[x - t0 for x in st], diameters=model.diameters,
                  chamfers=chamfers, rounds=model.rounds, fillets=model.fillets, bore=model.bore, from_plane=precise, explained=model.explained,
                  used=model.used, unexplained=model.unexplained, notes=model.notes, source=model.source)


def simplify(model: Turned, max_fill_mm: float = 4.0, same_d: float = 0.6) -> Turned:
    """Het eenvoudigste profiel: buren met (bijna) dezelfde diameter worden één trap, en een kort trapje waarvan de
    diameter tussen die van zijn buren ligt, is de opvulling van een binnenhoek (die zien de silhouetten niet: de
    omhullende is daar te vol, nooit te dun) en gaat op in de kleinste buur."""
    st, d = list(model.stations), list(model.diameters)
    changed = True
    while changed and len(d) > 1:
        changed = False
        for k in range(len(d) - 1):
            if abs(d[k] - d[k + 1]) < same_d:
                w0, w1 = st[k + 1] - st[k], st[k + 2] - st[k + 1]
                d[k] = (d[k] * w0 + d[k + 1] * w1) / (w0 + w1)
                del d[k + 1], st[k + 1]
                changed = True
                break
        if changed:
            continue
        for k in range(1, len(d) - 1):
            if min(d[k - 1], d[k + 1]) < d[k] < max(d[k - 1], d[k + 1]) and st[k + 1] - st[k] < max_fill_mm:
                if d[k - 1] < d[k + 1]:  # de kleinste buur links: die loopt door tot de volgende grens
                    del st[k]
                else:
                    del st[k + 1]
                del d[k]
                changed = True
                break
    if len(d) == len(model.diameters):
        return model
    return Turned(p=model.p, a=model.a, stations=st, diameters=d, chamfers={}, bore=model.bore,
                  from_plane=[False] * len(st), explained=model.explained, used=model.used,
                  unexplained=model.unexplained, notes=model.notes, source=model.source)


SIL_BIN_MM = 0.5  # stapjes langs de as voor het startprofiel uit de mesh
SIL_SAME_R = 0.5  # zo dicht bij elkaar liggende stralen horen bij één trap (mm, plus 2%)
SIL_MIN_STEP_MM = 2.0  # een kortere trap in het startprofiel is een overgang (een schouder die de mesh afrondt)
SIL_MAX_STEPS = 8
SIL_MIN_OUTLINE = 0.9  # zoveel van de omtrek van het profiel binnen 1 px van de rand in de foto's (de draaidelen: 97-99%,
# een getrapt profiel om de koepel: hooguit 80%)
SIL_MIN_SHARE = 0.4  # zoveel van de mesh moet binnen 1 mm van het startprofiel liggen (de juiste oriëntatie: 66-74%,
# de verkeerde 11-15%; de omhullende vult onder een liggende as en in binnenhoeken)


def initial_profile(mesh: Mesh, axis: str) -> Turned | None:
    """Een startprofiel uit de mesh, zonder stereo: de as langs X (liggend) of Z (staand). De straal per stapje langs de
    as is de halve breedte van de mesh daar (de breedte zien de foto's van boven als rand, ook zonder textuur; de
    hoogte van een liggende as niet), en een liggende as rust op zijn grootste diameter."""
    V = mesh.V
    a = AXES[axis]
    if axis == "X":
        yc = 0.5 * float(np.sum(np.percentile(V[:, 1], [0.2, 99.8])))
        t, rad = V[:, 0], np.abs(V[:, 1] - yc)
    else:
        xc = 0.5 * float(np.sum(np.percentile(V[:, 0], [0.2, 99.8])))
        yc = 0.5 * float(np.sum(np.percentile(V[:, 1], [0.2, 99.8])))
        t, rad = V[:, 2], np.hypot(V[:, 0] - xc, V[:, 1] - yc)
    t_lo, t_hi = np.percentile(t, [0.2, 99.8])
    edges = np.arange(t_lo, t_hi + SIL_BIN_MM, SIL_BIN_MM)
    idx = np.digitize(t, edges) - 1
    r = np.full(len(edges) - 1, np.nan)
    for b in range(len(r)):
        sel = idx == b
        if sel.sum() >= 5:
            r[b] = np.percentile(rad[sel], 99)
    groups: list[list[int]] = []
    for b in range(len(r)):
        if not np.isfinite(r[b]):
            continue
        if groups and abs(r[b] - float(np.median(r[groups[-1]]))) < SIL_SAME_R + 0.02 * r[b] and b - groups[-1][-1] <= 2:
            groups[-1].append(b)
        else:
            groups.append([b])
    groups = [g for g in groups if len(g) * SIL_BIN_MM >= SIL_MIN_STEP_MM]
    merged: list[list[int]] = []
    for g in groups:
        if merged and abs(float(np.median(r[g])) - float(np.median(r[merged[-1]]))) < SIL_SAME_R:
            merged[-1] = merged[-1] + g
        else:
            merged.append(g)
    if not merged or len(merged) > SIL_MAX_STEPS:
        return None
    centers = 0.5 * (edges[:-1] + edges[1:])
    radii = [float(np.median(r[g])) for g in merged]
    stations = [float(t_lo)]
    for k in range(len(merged) - 1):
        stations.append(0.5 * (centers[merged[k][-1]] + centers[merged[k + 1][0]]))
    stations.append(float(t_hi))
    if axis == "X":
        p = np.array([stations[0], yc, max(radii)])
    else:
        p = np.array([xc, yc, stations[0]])
    t0 = stations[0]
    return Turned(p=p, a=a.copy(), stations=[x - t0 for x in stations], diameters=[2 * r_ for r_ in radii],
                  from_plane=[False] * len(stations), source="silhouetten")


def _on_mat(model: Turned, sil: Silhouettes) -> Turned:
    """Een staand draaideel staat met zijn begin-kant op de mat: daar is de hoogte 0 (de onderkant van de mesh ligt
    een fractie hoger of lager: daar is de rand onzeker)."""
    p, a = sil.to_mat(model.p, model.a)
    if abs(float(a[2])) < 0.9:
        return model
    dt = -float(p[2]) / float(a[2])
    p_part, _ = sil.to_part(p + dt * a, a)
    return replace(model, p=p_part, stations=[0.0] + [x - dt for x in model.stations[1:]])


def _mesh_on_profile(mesh: Mesh, model: Turned, tol: float = 1.0) -> float:
    """Welk deel van de hoekpunten van de mesh binnen `tol` mm van het rondgedraaide profiel ligt."""
    d = mesh.V - model.p
    t = d @ model.a
    rho = np.linalg.norm(d - np.outer(t, model.a), axis=1)
    return float(np.mean(profile_distance(t, rho, model.profile(), closed=False) < tol))


def _fit_on_silhouettes(model: Turned, sil: Silhouettes, lying: bool, log=None) -> Turned:
    model = refine_on_silhouettes(model, sil, free_direction=lying, gate_px=4.0, max_change=3.0)
    model = simplify(model)
    model = refine_stations(model, sil, fixed_start=not lying)
    model = simplify(model)
    model = refine_on_silhouettes(model, sil, free_direction=lying, gate_px=3.0, max_change=1.0)
    model = refine_stations(model, sil, window=1.0, fixed_start=not lying, log=log)
    return refine_on_silhouettes(model, sil, free_direction=lying, gate_px=3.0, max_change=1.0, log=log)


def from_silhouettes(mesh: Mesh, sil: Silhouettes, log=None) -> tuple[list[Turned], str]:
    """Draaideel zonder stereo (v0.20): voor een liggende (X) en een staande (Z) as een startprofiel uit de mesh, dan
    de diameters en de as, de grenzen, en nog eens de diameters op de silhouetten. Bij een staand draaideel vult de
    omhullende een binnenhoek die naar boven open is (boven een brede voet naast een smalle pen): van boven kijkt geen
    foto erlangs. Een trap daar met een diameter tussen die van zijn buren kan dus opvulling zijn: dan ook het profiel
    zonder die trap. Een profiel telt alleen als zijn omtrek in de foto's op de rand ligt (`outline_fit`: minstens 90%
    binnen 1 px; dat deel staat in `explained`): een getrapt profiel om een gebogen vorm valt zo af. Geeft de
    kandidaten, de eenvoudigste eerst (de pijplijn kiest er een op de silhouet-IoU), en anders waarom niet."""
    out, why = [], "op de silhouetten geen profiel met trappen gevonden"
    for axis in ("X", "Z"):
        model = initial_profile(mesh, axis)
        if model is None:
            continue
        lying = axis == "X"
        if not lying:
            model = _on_mat(model, sil)
        model = refine_on_silhouettes(model, sil, free_direction=lying, gate_px=4.0, max_change=3.0)
        share = _mesh_on_profile(mesh, model)
        if share < SIL_MIN_SHARE:  # de andere oriëntatie: de mesh ligt niet om deze as
            if log is not None:
                log(f"draaideel {model.orientation()}: niet verder, {100 * share:.0f}% van de mesh ligt op het profiel")
            continue
        fits = [_fit_on_silhouettes(model, sil, lying, log=log)]
        if not lying:
            plain = simplify(fits[0], max_fill_mm=math.inf)
            if len(plain.diameters) < len(fits[0].diameters):
                if log is not None:
                    log("draaideel: ook zonder de trappen die opvulling van een binnenhoek kunnen zijn")
                fits.insert(0, _fit_on_silhouettes(plain, sil, lying, log=log))
        for m in fits:
            if len(m.diameters) > SIL_MAX_STEPS:
                continue
            rms, on_edge = outline_fit(m, sil)
            if log is not None:
                log(f"draaideel ({m.orientation()}, {len(m.diameters)} trap{'pen' if len(m.diameters) > 1 else ''}): "
                    f"{100 * on_edge:.0f}% van de omtrek binnen 1 px van de rand in de foto's (rms {rms:.2f} px)")
            if on_edge < SIL_MIN_OUTLINE:
                why = (f"het beste profiel met trappen ligt in de foto's maar voor {100 * on_edge:.0f}% binnen 1 px van "
                       f"de rand (een draaideel: 97-99%); de vorm is waarschijnlijk gebogen")
                continue
            out.append(replace(m, explained=on_edge))
    return out, why


CROSS_DEG = 3.0  # een dwarsgat: zijn as binnen zoveel graden loodrecht op de as van het draaideel
CROSS_MM = 1.0  # en binnen zoveel mm van die as


def radius_at(model: Turned, t: float) -> float:
    """De straal van de trap op plaats t langs de as."""
    k = int(np.clip(np.searchsorted(model.stations, t) - 1, 0, len(model.diameters) - 1))
    return model.diameters[k] / 2


def add_cross_holes(model: Turned, shapes: list[Shape], views, K: np.ndarray, R: np.ndarray, t_pf: np.ndarray, sil,
                    log=None) -> Turned:
    """Dwarsgaten (v0.25): een gat loodrecht op de as van het draaideel, dat door die as gaat (een gat voor een pen).
    Eerst een herkende boring rondom die zo ligt (tot v0.24 gemeld als vorm die het model niet verklaarde); daarna, als
    de foto's door het model heen de mat zien, daar het gat dat de vrije vorm miste (zoals bij een extrusiedeel,
    v0.22): de richting de gemiddelde kijkrichting door die stukken mat (loodrecht op de as), de plaats waar die
    kijkstralen de as het dichtst naderen, de diameter en de plaats langs de as eerst grof gezocht op de overlap van het
    doorkijkje met de mat. Allebei daarna op de silhouetten gefit: de randen van een dwarsgat zijn zadelvormig (waar
    het gat de cilinder van de trap snijdt). Geeft het model met de gaten."""
    from dataclasses import replace

    from .extrusion import Hole, best_lens, refine_hole, see_through_point
    from .freeform import see_through_blobs
    cos_t, sin_t = math.cos(math.radians(CROSS_DEG)), math.sin(math.radians(CROSS_DEG))
    holes, used, found = list(model.cross_holes), list(model.used), []

    def snap_dir(a):
        a = _unit(a - float(a @ model.a) * model.a)
        k = int(np.argmax(np.abs(a)))  # een gat heeft geen voorkeurskant: de grootste component positief
        return np.eye(3)[k] if abs(a[k]) > cos_t else a * np.sign(a[k])

    def cross_hole(t, a, r, name):
        rad = radius_at(model, t)
        return Hole(p=model.p + t * model.a, a=a, t0=-rad, t1=rad, diameter=2 * r, name=name, shaft_r=rad,
                    shaft_a=model.a.copy())

    for s in shapes:  # herkend: een boring rondom, loodrecht op de as en erdoorheen
        if not (s.kind == "cilinder" and s.hole and s.reliable and s.coverage_deg >= 270.0
                and abs(float(s.a @ model.a)) < sin_t):
            continue
        n = np.cross(model.a, s.a)  # de afstand tussen de twee assen, en waar ze elkaar het dichtst naderen
        if abs(float((s.p - model.p) @ n)) / np.linalg.norm(n) > CROSS_MM:
            continue
        t = float(np.cross(s.p - model.p, s.a) @ n / (n @ n))
        if not (model.stations[0] < t < model.stations[-1]):
            continue
        hole = cross_hole(t, snap_dir(s.a), s.r, s.name)
        fitted = refine_hole(hole, sil)
        holes.append(fitted[0] if fitted else hole)
        used.append(s.name)
        found.append(f"{s.name} Ø {2 * s.r:.3f} → {holes[-1].diameter:.3f}")
    model = replace(model, cross_holes=holes, used=used,
                    unexplained=[n for n in model.unexplained if n not in used])
    mesh = surface_mesh(model)
    blobs = see_through_blobs(Mesh((mesh.V - t_pf) @ R, mesh.F), views, K)
    if len(blobs) >= 2:  # gemist: waar de foto's door het model heen kijken
        X, look = see_through_point(blobs, views, K, R, t_pf)
        a = snap_dir(look)
        t = float((X - model.p) @ model.a)
        if model.stations[0] + 1.0 < t < model.stations[-1] - 1.0:
            name = f"dwarsgat (toegevoegd) {len(holes) + 1}"
            sc, off, r = best_lens(blobs, views, K, R, t_pf, lambda off, r: cross_hole(t + off[0], a, r, name),
                                   min(15.0, radius_at(model, t) - 0.5), dims=1)
            if sc >= 0.5:
                hole = cross_hole(t + off[0], a, r, name)
                fitted = refine_hole(hole, sil)
                hole = fitted[0] if fitted else hole
                holes.append(hole)
                found.append(f"toegevoegd waar de foto's door het model heen kijken: Ø {hole.diameter:.3f} "
                             f"(doorkijkje IoU {sc:.2f} in {len(blobs)} foto's"
                             + (", op de silhouetten gefit)" if hole.precise else ")"))
                note = (f"dwarsgat {len(holes)} herkende de vrije vorm niet: toegevoegd waar de foto's door het model "
                        "heen de mat zien")
                model = replace(model, cross_holes=holes, notes=model.notes + [note])
            elif log is not None:
                log(f"draaideel: geen dwarsgat gevonden waar de foto's door het model heen kijken (beste IoU {sc:.2f})")
    if log is not None and found:
        log("draaideel: dwarsgat " + "; ".join(found))
    return model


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
    """Het rondgedraaide profiel als gesloten mesh (assenstelsel van het onderdeel), naar buiten gericht; met
    dwarsgaten uit het solid."""
    if model.cross_holes:
        from .render import tessellate
        V, F = tessellate(build(model), 0.02, 0.1)
        return Mesh(V, F)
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

END_TRADEOFF_MM = 0.4  # op de silhouetten passen een faas aan een uiteinde en de plaats van dat uiteinde bijna even
CHAMFER_TRADEOFF_MM = 0.5  # goed bij 0,5 mm meer faas en 0,4 mm verder (§3v): zoveel extra in hun U95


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
    if kind == "afronding":  # (v0.28) de straal van een boog in het profiel, uit de mesh
        return 0.2 + 0.2 * h + 0.04 * value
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
    last = len(model.stations) - 1
    # op de silhouetten ruilen een faas aan een uiteinde en de plaats van dat uiteinde tegen elkaar af; op een schouder
    # niet (v0.27: de rand van de dunne trap legt de grens vast; 0,5 mm faas meer of minder kostte 6x zoveel)
    traded = {i for i in (0, last) if model.source == "silhouetten" and i in model.chamfers}
    for i in range(1, len(model.stations)):
        precise = model.from_plane[0] and model.from_plane[i]
        u = u95_turned("plaats", model.stations[i], h, precise)
        if 0 in traded or i in traded:  # een uiteinde met een faas op de silhouetten (alles telt vanaf de begin-kant)
            u += END_TRADEOFF_MM
        name = "totale lengte" if i == len(model.stations) - 1 else f"grens {i}"
        stations.append(do(name, model.stations[i], u, "plaats").value)
    chamfers = {}
    for i, (length, depth) in model.chamfers.items():
        where = "begin" if i == 0 else "eind" if i == len(model.stations) - 1 else f"grens {i}"
        angle = math.degrees(math.atan2(depth, length))
        extra = CHAMFER_TRADEOFF_MM if i in traded else 0.0
        if abs(angle - 45.0) < 10.0:  # een faas onder 45°: één maat
            c = do(f"faas {where}", 0.5 * (length + depth), u95_turned("faas", 0.5 * (length + depth), h) + extra,
                   "faas").value
            chamfers[i] = (c, c)
        else:
            lg = do(f"faas {where} lengte", length, u95_turned("faas", length, h) + extra, "faas").value
            dp = do(f"faas {where} diepte", depth, u95_turned("faas", depth, h) + extra, "faas").value
            chamfers[i] = (lg, dp)
    rounds, fillets = {}, {}
    for out_, src, kind in ((rounds, model.rounds, "afronding"), (fillets, model.fillets, "holle afronding")):
        for i, r in src.items():  # (v0.28)
            where = "begin" if i == 0 else "eind" if i == len(model.stations) - 1 else f"grens {i}"
            out_[i] = do(f"{kind} {where}", r, u95_turned("afronding", r, h), "faas").value
    bore = model.bore
    if bore > 0:
        bore = do("boring diameter", bore, u95_turned("diameter", bore, h) + 0.2, "diameter").value
    cross = []
    for k, hole in enumerate(model.cross_holes):  # (v0.25) de diameter, en waar het gat de as kruist
        from dataclasses import replace as _replace

        from .extrusion import u95_extruded
        dia = do(f"dwarsgat {k + 1} Ø", hole.diameter, u95_extruded("gat", hole.diameter, h, hole.precise),
                 "diameter").value
        t = float((hole.p - model.p) @ model.a)
        t_s = do(f"dwarsgat {k + 1} plaats", t, u95_turned("plaats", t, h), "plaats").value
        cross.append(_replace(hole, p=model.p + t_s * model.a, diameter=dia))
    out = Turned(p=model.p, a=model.a, stations=stations, diameters=diam, chamfers=chamfers, bore=bore,
                 from_plane=model.from_plane, explained=model.explained, used=model.used,
                 unexplained=model.unexplained, notes=model.notes, source=model.source, cross_holes=cross,
                 rounds=rounds, fillets=fillets)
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
        if s.name.startswith(("faas", "boring", "afronding", "holle afronding")):
            out.append(row(s.name, s.measured, s.value, s.u95, s.snapped, s.reason))
    for s in snaps:
        if s.name.startswith("dwarsgat"):
            where = "waar het gat de as kruist, vanaf de begin-kant: " if s.name.endswith("plaats") else ""
            out.append(row(s.name, s.measured, s.value, s.u95, s.snapped, where + s.reason))
    return out


def _mm(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def build(model: Turned):
    """Het CadQuery-solid: het profiel in het vlak door de as, rondgedraaid om de as."""
    import cadquery as cq
    n = _basis(model.a)[0]
    plane = cq.Plane(origin=tuple(map(float, model.p)), xDir=tuple(map(float, model.a)), normal=tuple(map(float, n)))
    start, stukken = model.pieces()
    wp = cq.Workplane(plane).moveTo(*start)
    for st in stukken:
        wp = wp.lineTo(*st[1]) if st[0] == "lijn" else wp.threePointArc(st[1], st[2])
    solid = wp.close().revolve(360, (0, 0, 0), (1, 0, 0))
    for h in model.cross_holes:  # door de hele trap, en een halve mm verder
        start = h.p + (h.t0 - 0.5) * h.a
        cyl = cq.Solid.makeCylinder(h.diameter / 2, h.t1 - h.t0 + 1.0, cq.Vector(*map(float, start)),
                                    cq.Vector(*map(float, h.a)))
        solid = solid.cut(cq.Workplane().add(cyl))
    return solid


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
    rd, fl = [], []  # (v0.28) afrondingen: op de hoek van de grootste trap, en hol in de binnenhoek
    for target, src, kind in ((rd, model.rounds, "afronding"), (fl, model.fillets, "holle afronding")):
        for i, r in sorted(src.items()):
            where = "begin" if i == 0 else "eind" if i == len(model.stations) - 1 else f"grens {i}"
            var = kind.replace(" ", "_") + "_" + where.replace(" ", "")
            lines.append(f"{var} = {_fmt(r)}{note(f'{kind} {where}')}  # straal")
            target.append(f"{i}: {var}")
    lines.append(f"boring = {_fmt(model.bore)}{note('boring diameter') or '  # doorgaande boring (0: geen)'}")
    cuts = []
    for k, hole in enumerate(model.cross_holes):  # dwarsgaten (v0.25): door de as, loodrecht erop
        n_ = k + 1
        t = float((hole.p - model.p) @ model.a)
        lines.append(f"dwarsgat{n_}_d = {_fmt(hole.diameter)}{note(f'dwarsgat {n_} Ø')}")
        lines.append(f"dwarsgat{n_}_plaats = {_fmt(t)}{note(f'dwarsgat {n_} plaats')}")
        lines.append(f"dwarsgat{n_}_richting = (" + ", ".join(_fmt(v) for v in hole.a) + ")  # loodrecht op de as")
        length = hole.t1 - hole.t0 + 1.0
        cuts += [f"kruising = cq.Vector(*as_punt) + cq.Vector(*as_richting) * dwarsgat{n_}_plaats",
                 (f"model = model.cut(cq.Workplane().add(cq.Solid.makeCylinder(dwarsgat{n_}_d / 2, {_fmt(length)}, "
                  f"kruising - cq.Vector(*dwarsgat{n_}_richting) * {_fmt(length / 2)}, "
                  f"cq.Vector(*dwarsgat{n_}_richting))))")]
    posities = "[0.0, " + "".join(f"grens{i}, " for i in range(1, len(model.stations) - 1)) + "lengte]"
    diameters = "[" + ", ".join(f"d{k + 1}" for k in range(m)) + "]"
    n = _basis(model.a)[0]
    helper = inspect.getsource(profiel_punten)
    if rd or fl:
        helper += "\n\n" + inspect.getsource(profiel_met_afrondingen) + "\n\n" + inspect.getsource(profiel_stukken)
        lines.insert(lines.index("import cadquery as cq"), "import math")
        body = [(f"begin, stukken = profiel_stukken({posities}, {diameters}, {{{', '.join(fz)}}}, {{{', '.join(rd)}}}, "
                 f"{{{', '.join(fl)}}}, boring)"),
                "vlak = cq.Plane(origin=as_punt, xDir=as_richting, normal=loodrecht)",
                "rand = cq.Workplane(vlak).moveTo(*begin)",
                "for stuk in stukken:",
                "    rand = rand.lineTo(*stuk[1]) if stuk[0] == \"lijn\" else rand.threePointArc(stuk[1], stuk[2])",
                "model = rand.close().revolve(360, (0, 0, 0), (1, 0, 0))"]
    else:
        body = [f"profiel = profiel_punten({posities}, {diameters}, {{{', '.join(fz)}}}, boring)",
                "vlak = cq.Plane(origin=as_punt, xDir=as_richting, normal=loodrecht)",
                "model = cq.Workplane(vlak).polyline(profiel).close().revolve(360, (0, 0, 0), (1, 0, 0))"]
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
        *body,
        *cuts,
        "",
        "",
        'if __name__ == "__main__":',
        '    cq.exporters.export(model, "model.step")',
        '    print("model.step geschreven")',
        "",
    ]
    return "\n".join(lines)
