"""Extrusiedeel (v0.21, V20 niveau 2): een onderdeel dat langs één as overal hetzelfde profiel heeft (een L-beugel, een
U- of T-profiel), met doorgaande gaten, als parametrisch model.

Een plat onderdeel (route A) is een profiel uitgetrokken langs Z. Een L-beugel die op zijn plaat ligt, is net zo
eenvoudig: een L uitgetrokken langs een liggende as. Uit de vrije vorm komen de vlakken (primitives.py); is er een
richting waarlangs precies twee vlakken de uiteinden afsluiten en alle andere vlakken evenwijdig lopen, dan is het een
extrusiedeel:

1. De as: de normaal van een betrouwbaar vlak, waarbij de vlakken loodrecht op die as alleen aan de twee uiteinden van
   de mesh liggen (geen trede halverwege) en er geen schuin vlak overblijft.
2. Het profiel: elk vlak langs de as is een lijn in het profielvlak. Die lijnen verdelen het in cellen; een cel hoort
   bij het profiel als hij in de doorsneden van de mesh op een paar plaatsen langs de as (meestal) binnen ligt. De rand
   van die cellen samen is het profiel: elke zijde ligt op een vlak.
3. De gaten: een boring rondom loodrecht op de as (door een wand van het profiel) of langs de as (door de hele lengte).
4. De toets: van het met stereo gemeten oppervlak moet minstens 90% binnen 0,5 mm van het model liggen. De pijplijn
   toetst daarna de silhouetten.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .freeform import Mesh
from .primitives import Shape, _unit, vertex_areas

# de namen van de maten van een extrusiedeel (voor de stresstest; de plaats van een gat, 'gat 1 x', heet zoals in route A)
NAME_RE = re.compile(r"^([xyzuv] \d+|schuin \d+( hoek)?|lengte|gat \d+ Ø|R \d+)$")
PARALLEL_DEG = 3.0  # een vlak langs de as: zijn normaal binnen zoveel graden loodrecht op de as; een eindvlak: evenwijdig
CAP_MM = 1.5  # zo dicht bij het uiterste van de mesh langs de as moet een eindvlak liggen
SAME_LINE_MM = 0.5  # vlakken met dezelfde richting en zo dicht bij elkaar liggen op één lijn van het profiel
SNAP_MM = 0.25  # v0.26: een kort vlak dat over zijn eigen lengte minder dan dit van een as afwijkt, ligt erlangs
SLICES = (0.2, 0.35, 0.5, 0.65, 0.8)  # doorsneden langs de as (deel van de lengte) om de cellen in te delen
MIN_CELL_MM2 = 0.5
EXPLAIN_MM = 0.5
MIN_EXPLAINED = 0.9
THROUGH = 0.5  # een gat is doorgaand als de boring minstens zo'n deel van de wand beslaat
FILLET_MM = 0.75  # het midden van een afronding ligt binnen zoveel van de straal van beide lijnen die hij raakt


@dataclass
class Hole:
    """Een doorgaand gat: de as door `p` in de richting `a` (assenstelsel van het onderdeel), van t0 tot t1 langs de
    as (de wand), en de diameter."""

    p: np.ndarray
    a: np.ndarray
    t0: float
    t1: float
    diameter: float
    name: str = ""
    precise: bool = False  # diameter en plaats op de silhouetten gefit (anders uit de mesh)
    # een dwarsgat door een cilinder (v0.25, een draaideel): de straal en de richting van die cilinder, waarvan de as door
    # p gaat; de randen zijn dan zadelvormig (0: door een vlakke wand, met randen op t0 en t1)
    shaft_r: float = 0.0
    shaft_a: np.ndarray | None = None


@dataclass
class Extruded:
    """Een extrusiedeel in het assenstelsel van het onderdeel: het profiel in het vlak door `o` met assen `u`, `v`,
    uitgetrokken langs `d` over `length`. Het profiel is een veelhoek (u, v vanaf o, tegen de klok in) waarvan elke
    zijde op een lijn ligt: `lines` (hoek van de normaal naar buiten in graden, afstand vanaf o), `edges` per zijde
    het nummer van zijn lijn. `from_plane` per lijn: uit een gemeten vlak (anders de rand van de mesh)."""

    o: np.ndarray
    u: np.ndarray
    v: np.ndarray
    d: np.ndarray
    length: float
    lines: list[tuple[float, float]]
    edges: list[int]
    holes: list[Hole] = field(default_factory=list)
    radii: dict[int, float] = field(default_factory=dict)  # per hoekpunt de straal van zijn afronding (v0.23)
    radii_precise: bool = False  # de stralen op de silhouetten gefit (v0.24; anders uit de mesh)
    bends: dict[int, int] = field(default_factory=dict)  # buitenbocht → binnenbocht (gebogen plaat: om hetzelfde midden)
    from_plane: list[bool] = field(default_factory=list)
    cap_from_plane: tuple[bool, bool] = (True, True)
    explained: float = 0.0
    used: list[str] = field(default_factory=list)
    unexplained: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def vertices(self) -> list[tuple[float, float]]:
        return profiel_uit_lijnen(self.lines, self.edges)

    def orientation(self) -> str:
        from .primitives import axis_label
        ax = axis_label(self.d)
        return f"uitgetrokken langs {ax}" if ax else "uitgetrokken langs een schuine as"


def profiel_uit_lijnen(lijnen, zijden):
    """De hoekpunten van het profiel: elke zijde ligt op een lijn (hoek van de normaal naar buiten in graden, afstand
    vanaf de oorsprong); een hoekpunt is het snijpunt van de lijnen van twee opeenvolgende zijden.

    lijnen: [(hoek, afstand), ...]; zijden: per zijde van het profiel, op volgorde tegen de klok in, het nummer van
    zijn lijn."""
    def normaal(k):
        h = math.radians(lijnen[k][0])
        return math.cos(h), math.sin(h), lijnen[k][1]

    punten = []
    for i in range(len(zijden)):
        a1, b1, c1 = normaal(zijden[i - 1])
        a2, b2, c2 = normaal(zijden[i])
        det = a1 * b2 - a2 * b1
        punten.append(((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det))
    return punten


def profiel_met_afrondingen(punten, stralen):
    """De rand van het profiel met afgeronde hoeken: bij hoekpunt i met straal stralen[i] een boog die de zijden aan
    beide kanten raakt (een bolle hoek wordt afgerond, een holle opgevuld). Geeft het beginpunt en de stukken daarna,
    tegen de klok in: ("lijn", eindpunt) of ("boog", een punt halverwege, eindpunt)."""
    n = len(punten)

    def hoek(i):
        r = stralen.get(i, 0.0)
        if r <= 0:
            return None
        (ax, ay), (px, py), (bx, by) = punten[i - 1], punten[i], punten[(i + 1) % n]
        li, lo = math.hypot(px - ax, py - ay), math.hypot(bx - px, by - py)
        dix, diy, dox, doy = (px - ax) / li, (py - ay) / li, (bx - px) / lo, (by - py) / lo
        draai = math.atan2(dix * doy - diy * dox, dix * dox + diy * doy)  # naar links (een bolle hoek): positief
        t = r * math.tan(abs(draai) / 2)
        t1, t2 = (px - dix * t, py - diy * t), (px + dox * t, py + doy * t)
        s = 1.0 if draai > 0 else -1.0
        cx, cy = t1[0] - diy * r * s, t1[1] + dix * r * s  # het midden: links of rechts van de inkomende zijde
        d = math.hypot(px - cx, py - cy)
        return t1, (cx + (px - cx) * r / d, cy + (py - cy) * r / d), t2

    hoeken = [hoek(i) for i in range(n)]
    start = hoeken[0][2] if hoeken[0] else tuple(punten[0])
    stukken = []
    for i in [*range(1, n), 0]:
        if hoeken[i]:
            stukken += [("lijn", hoeken[i][0]), ("boog", hoeken[i][1], hoeken[i][2])]
        else:
            stukken.append(("lijn", tuple(punten[i])))
    return start, stukken


def _arc(a, m, b, n: int) -> list[tuple[float, float]]:
    """n punten op de boog door a, m en b (zonder a)."""
    (ax, ay), (mx, my), (bx, by) = a, m, b
    d = 2 * (ax * (my - by) + mx * (by - ay) + bx * (ay - my))
    ux = ((ax * ax + ay * ay) * (my - by) + (mx * mx + my * my) * (by - ay) + (bx * bx + by * by) * (ay - my)) / d
    uy = ((ax * ax + ay * ay) * (bx - mx) + (mx * mx + my * my) * (ax - bx) + (bx * bx + by * by) * (mx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    t0, tm, t1 = (math.atan2(y - uy, x - ux) for x, y in (a, m, b))
    left = (tm - t0) % (2 * math.pi) < (t1 - t0) % (2 * math.pi)
    span = (t1 - t0) % (2 * math.pi) if left else -((t0 - t1) % (2 * math.pi))
    return [(ux + r * math.cos(t0 + span * k / n), uy + r * math.sin(t0 + span * k / n)) for k in range(1, n + 1)]


def outline(model: Extruded, n_arc: int = 12) -> np.ndarray:
    """De rand van het profiel als veelhoek (u, v vanaf o), met de bogen in stukjes."""
    start, stukken = profiel_met_afrondingen(model.vertices(), model.radii)
    pts, cur = [start], start
    for st in stukken:
        pts += [st[1]] if st[0] == "lijn" else _arc(cur, st[1], st[2], n_arc)
        cur = pts[-1]
    P = np.array(pts[:-1], float)  # de laatste is weer het begin
    return P


# ----------------------------------------------------------------------------- herkennen

def _frame(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """De assen van het profielvlak: v zo veel mogelijk omhoog (Z), u = d × v; staat de as rechtop, dan u = X."""
    z = np.array([0.0, 0.0, 1.0])
    v = z - (z @ d) * d
    if np.linalg.norm(v) < 0.2:
        v = np.array([0.0, 1.0, 0.0]) - d[1] * d
    v = _unit(v)
    return _unit(np.cross(d, v)), v


def _slice(mesh: Mesh, d: np.ndarray, t: float, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """De doorsnede van de mesh met het vlak d · x = t: lijnstukken (A, B) in (u, v)."""
    s = mesh.V @ d - t
    s = np.where(s == 0.0, 1e-9, s)
    sf = s[mesh.F]
    neg = (sf < 0).sum(axis=1)
    F = mesh.F[(neg == 1) | (neg == 2)]
    sf = s[F]
    pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):  # per driehoek de twee randen die het vlak kruisen
        cross = (sf[:, i] < 0) != (sf[:, j] < 0)
        w = sf[:, i] / np.where(cross, sf[:, i] - sf[:, j], 1.0)
        P = mesh.V[F[:, i]] + w[:, None] * (mesh.V[F[:, j]] - mesh.V[F[:, i]])
        pts.append(np.where(cross[:, None], P, np.nan))
    pts = np.stack(pts, axis=1)  # (n, 3 randen, 3); per driehoek kruisen precies twee randen het vlak
    first = np.argsort(np.isnan(pts[..., 0]), axis=1, kind="stable")[:, :2]
    rows = np.arange(len(pts))
    A, B = pts[rows, first[:, 0]], pts[rows, first[:, 1]]
    return np.column_stack([A @ u, A @ v]), np.column_stack([B @ u, B @ v])


def _inside(Q: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Liggen de punten Q binnen de doorsnede (even-oneven: hoe vaak kruist een straal naar +u de lijnstukken)?"""
    out = np.zeros(len(Q), bool)
    for k in range(0, len(Q), 64):
        q = Q[k:k + 64, None, :]
        spans = (A[None, :, 1] > q[..., 1]) != (B[None, :, 1] > q[..., 1])
        dv = np.where(spans, B[None, :, 1] - A[None, :, 1], 1.0)
        u_x = A[None, :, 0] + (q[..., 1] - A[None, :, 1]) * (B[None, :, 0] - A[None, :, 0]) / dv
        out[k:k + 64] = ((spans & (u_x > q[..., 0])).sum(axis=1) % 2) == 1
    return out


def _clip(poly: np.ndarray, n: np.ndarray, c: float) -> np.ndarray:
    """Het deel van een convexe veelhoek waar n · x <= c."""
    out = []
    for i in range(len(poly)):
        P, Q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = P @ n - c, Q @ n - c
        if fp <= 0:
            out.append(P)
        if (fp < 0) != (fq < 0) and fp != fq:
            out.append(P + (Q - P) * fp / (fp - fq))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


def _area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _union(cells: list[np.ndarray]) -> np.ndarray | None:
    """De rand van een stel aangrenzende cellen van een lijnverdeling (zonder T-knopen): de zijden die maar bij één
    cel horen, aan elkaar geregen. Eén buitenrand, tegen de klok in; None als het geen enkel stuk zonder gat is."""
    def key(P):
        return (round(float(P[0]), 5), round(float(P[1]), 5))

    edges = {}
    for c in cells:
        c = c if _area(c) > 0 else c[::-1]
        for i in range(len(c)):
            a, b = key(c[i]), key(c[(i + 1) % len(c)])
            if a != b:
                edges[(a, b)] = True
    boundary = {a: b for (a, b) in edges if (b, a) not in edges}
    if not boundary:
        return None
    start = next(iter(boundary))
    loop, cur = [start], boundary[start]
    while cur != start and len(loop) <= len(boundary):
        loop.append(cur)
        cur = boundary.get(cur)
        if cur is None:
            return None
    if len(loop) != len(boundary):  # meer dan één rand: een profiel met een gat erin, of losse stukken
        return None
    P = np.array(loop, float)
    keep = []  # hoekpunten op een rechte lijn weg
    for i in range(len(P)):
        a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 1e-6 * np.linalg.norm(b - a) * np.linalg.norm(c - b):
            keep.append(b)
    return np.array(keep)


def detect(mesh: Mesh, shapes: list[Shape], stereo: np.ndarray | None = None) -> tuple[Extruded | None, str]:
    """Is de mesh (assenstelsel van het onderdeel) een extrusiedeel? Geeft (het model, '') of (None, waarom niet)."""
    planes = [s for s in shapes if s.kind == "vlak" and s.reliable]
    if len(planes) < 4:
        return None, "te weinig betrouwbare vlakken"
    V = mesh.V
    W = vertex_areas(mesh)
    measured = stereo.astype(bool) if stereo is not None and len(stereo) == len(V) else np.ones(len(V), bool)
    cos_t, sin_t = math.cos(math.radians(PARALLEL_DEG)), math.sin(math.radians(PARALLEL_DEG))
    axes = []
    for s in sorted(planes, key=lambda s: -s.area):
        d = s.n if s.n[int(np.argmax(np.abs(s.n)))] > 0 else -s.n
        k = int(np.argmax(np.abs(d)))
        if abs(d[k]) > cos_t:  # binnen 3° van X, Y of Z: precies daarlangs
            d = np.eye(3)[k]
        if all(abs(float(d @ e)) < cos_t for e in axes):
            axes.append(d)
    why = "geen richting waarlangs het profiel overal hetzelfde is"
    best = None
    for d in axes:
        model, reason = _try_axis(mesh, planes, shapes, d, V, W, measured, cos_t, sin_t)
        if model is None:
            why = reason if best is None else why
            continue
        if best is None or model.explained > best.explained:
            best = model
    if best is None:
        return None, why
    if best.explained < MIN_EXPLAINED:
        return None, f"het uitgetrokken profiel verklaart {100 * best.explained:.0f}% van het gemeten oppervlak"
    return best, ""


def _try_axis(mesh, planes, shapes, d, V, W, measured, cos_t, sin_t):
    t_all = V @ d
    t_lo, t_hi = float(np.percentile(t_all, 0.2)), float(np.percentile(t_all, 99.8))
    caps = [s for s in planes if abs(float(s.n @ d)) > cos_t]
    sides = [s for s in planes if abs(float(s.n @ d)) < sin_t]
    along = {id(s) for s in caps + sides}  # (een Shape met arrays vergelijkt niet met ==)
    oblique = sum(s.area for s in planes if id(s) not in along)
    if oblique > 0.05 * sum(s.area for s in planes):
        return None, "er zijn schuine vlakken ten opzichte van elke richting"
    ends = {}
    for s in caps:
        t = float(s.c @ d)
        side = "lo" if float(s.n @ d) < 0 else "hi"
        if abs(t - (t_lo if side == "lo" else t_hi)) > CAP_MM:
            return None, "langs elke richting ligt er een vlak halverwege (een trede)"
        q = s.area * (s.stereo if np.isfinite(s.stereo) else 0.5)
        if side not in ends or q > ends[side][0]:
            ends[side] = (q, s)
    if len(sides) < 3:
        return None, "te weinig vlakken langs de as"
    u, v = _frame(d)
    t0 = float(ends["lo"][1].c @ d) if "lo" in ends else _cap_from_mesh(mesh, d, t_lo, -1.0, W, measured)
    t1 = float(ends["hi"][1].c @ d) if "hi" in ends else _cap_from_mesh(mesh, d, t_hi, 1.0, W, measured)
    cap_precise = ("lo" in ends or not np.isnan(t0), "hi" in ends or not np.isnan(t1))
    t0 = t_lo if np.isnan(t0) else t0
    t1 = t_hi if np.isnan(t1) else t1
    if t1 - t0 < 2.0:
        return None, "te kort langs de as"
    # de lijnen van de vlakken langs de as, in (u, v)
    lines = []  # [n (2,), c, oppervlak, namen, plaats uit het vlak]
    for s in sides:
        n2 = _unit(np.array([float(s.n @ u), float(s.n @ v)]))
        k = int(np.argmax(np.abs(n2)))
        P2 = np.column_stack([V[s.idx] @ u, V[s.idx] @ v])
        short = float(np.ptp(P2 @ [-n2[1], n2[0]])) * math.sqrt(max(0.0, 1.0 - n2[k] ** 2)) < SNAP_MM
        precise = abs(n2[k]) > cos_t
        if precise or short:  # binnen 3° van u of v: precies daarlangs (rechte profielen blijven recht). (v0.26) Ook
            # een kort vlak dat er over zijn lengte minder dan SNAP_MM van afwijkt (de kopse kant van een 3 mm dik been,
            # 3,4° scheef in de mesh), maar zijn plaats komt dan niet precies uit het vlak: die op de silhouetten
            n2 = np.sign(n2[k]) * np.eye(2)[k]
        c = float(n2 @ [s.c @ u, s.c @ v])  # door het midden van het vlak (een kanteling tot 3° telt dan niet)
        for ln in lines:
            if float(ln[0] @ n2) > cos_t and abs(ln[1] - c) < SAME_LINE_MM:
                ln[1] = (ln[1] * ln[2] + c * s.area) / (ln[2] + s.area)
                ln[2] += s.area
                ln[3].append(s.name)
                ln[4] = ln[4] or precise
                break
        else:
            lines.append([n2, c, s.area, [s.name], precise])
    # afrondingen langs de as (v0.23): een (deel)cilinder met de as langs d die twee lijnen raakt. Het midden van een
    # bolle ligt in het materiaal, op de straal van beide lijnen; van een holle erbuiten
    fillets = []  # (het scherpe hoekpunt Q, het midden, de straal, bol, naam)
    for s in shapes:
        if s.kind != "cilinder" or not s.reliable or s.coverage_deg >= 270.0 or abs(float(s.a @ d)) < cos_t:
            continue
        c2 = np.array([float(s.p @ u), float(s.p @ v)])
        bol = not s.hole
        near = [ln for ln in lines if abs((ln[1] - ln[0] @ c2 if bol else ln[0] @ c2 - ln[1]) - s.r) < FILLET_MM]
        corners = [np.linalg.solve(np.array([a_[0], b_[0]]), [a_[1], b_[1]])
                   for i_, a_ in enumerate(near) for b_ in near[i_ + 1:] if abs(a_[0][0] * b_[0][1] - a_[0][1] * b_[0][0]) > 0.1]
        if corners:
            fillets.append((min(corners, key=lambda Q: np.linalg.norm(Q - c2)), c2, float(s.r), bol, s.name))
    U, Vv = V @ u, V @ v
    lo = np.array([np.percentile(U, 0.1) - 1.0, np.percentile(Vv, 0.1) - 1.0])
    hi = np.array([np.percentile(U, 99.9) + 1.0, np.percentile(Vv, 99.9) + 1.0])
    cells = [np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])]
    for n2, c, *_ in lines:
        new = []
        for cell in cells:
            for part in (_clip(cell, n2, c), _clip(cell, -n2, -c)):
                if len(part) and abs(_area(part)) > MIN_CELL_MM2:
                    new.append(part)
        cells = new
    # welke cellen binnen liggen: in de doorsneden van de mesh, per cel het midden en drie punten richting de hoeken
    slices = [_slice(mesh, d, t0 + f * (t1 - t0), u, v) for f in SLICES]
    Q, owner = [], []
    for k, cell in enumerate(cells):
        m = cell.mean(axis=0)
        far = cell[np.argsort(-np.linalg.norm(cell - m, axis=1))[:3]]
        Q += [m] + list(m + 0.5 * (far - m))
        owner += [k] * 4
    Q, owner = np.array(Q), np.array(owner)
    votes = np.mean([_inside(Q, A, B) for A, B in slices], axis=0)
    # de hoek die een bolle afronding wegneemt, hoort bij het scherpe profiel (bij plaatwerk is de buitenbocht ruimer dan
    # de plaat dik is: de cel van de scherpe hoek ligt dan grotendeels buiten het onderdeel)
    forced = [Q + 0.05 * _unit(c2 - Q) for Q, c2, _, bol, _ in fillets if bol]
    inside = [k for k in range(len(cells)) if np.mean(votes[owner == k]) > 0.5
              or any(_inside(f[None], cells[k], np.roll(cells[k], -1, axis=0))[0] for f in forced)]
    if not inside:
        return None, "het profiel is leeg"
    inside = _bridge(cells, inside, {k: float(np.mean(votes[owner == k])) for k in range(len(cells))})
    poly = _union([cells[k] for k in inside])
    if poly is not None:  # (v0.26) geen punt midden op een rechte zijde: twee zijden op één lijn hebben geen snijpunt
        a_, b_ = poly - np.roll(poly, 1, axis=0), np.roll(poly, -1, axis=0) - poly
        turn = np.abs(a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0])
        poly = poly[turn > 0.01 * np.linalg.norm(a_, axis=1) * np.linalg.norm(b_, axis=1)]  # een knik van minstens ~0,6°
    if poly is None or len(poly) < 3:
        return None, "het profiel is niet één stuk zonder gat"
    # een zijde zonder vlak ligt op de rand van het vak (1 mm buiten de mesh): terug naar de rand van de mesh
    for edge, inward in ((lo, 1.0), (hi, -1.0)):
        for ax in (0, 1):
            on = np.abs(poly[:, ax] - edge[ax]) < 1e-4  # (_union rondt af op 1e-5)
            poly[on, ax] = edge[ax] + inward * 1.0
    # de oorsprong: de onderste en de linkse rand van het profiel, op het begin-eindvlak
    origin2 = poly.min(axis=0)
    o = origin2[0] * u + origin2[1] * v + t0 * d
    P = poly - origin2
    line_list, edges, precise = [], [], []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n2 = _unit(np.array([b[1] - a[1], -(b[0] - a[0])]))  # naar buiten (tegen de klok in)
        c = float(n2 @ a)
        ang = math.degrees(math.atan2(n2[1], n2[0])) % 360.0
        match = next((k for k, (an, cc) in enumerate(line_list)
                      if abs((an - ang + 180) % 360 - 180) < 0.01 and abs(cc - c) < 1e-4), None)
        if match is None:
            line_list.append((ang, c))
            plane = any(ln[4] and float(ln[0] @ n2) > cos_t and abs(ln[1] - float(ln[0] @ origin2) - c) < 0.01
                        for ln in lines)
            precise.append(plane)
            match = len(line_list) - 1
        edges.append(match)
    used = [n for ln in lines for n in ln[3]] + [ends[k][1].name for k in ends]
    model = Extruded(o=o, u=u, v=v, d=d, length=t1 - t0, lines=line_list, edges=edges, from_plane=precise,
                     cap_from_plane=cap_precise, used=used)
    verts = np.array(model.vertices())
    for Q, _, r, bol, name in fillets:
        i = int(np.argmin(np.linalg.norm(verts - (Q - origin2), axis=1)))
        a_, b_ = verts[i] - verts[i - 1], verts[(i + 1) % len(verts)] - verts[i]
        left = a_[0] * b_[1] - a_[1] * b_[0] > 0
        if np.linalg.norm(verts[i] - (Q - origin2)) < 0.05 and left == bol and r > model.radii.get(i, 0.0):
            model.radii[i] = r
            model.used.append(name)
    model.radii = _fitting_radii(verts, model.radii)
    model.holes = _holes(model, shapes, V)
    model.used += [h.name for h in model.holes]
    model.explained, on = _explained(model, V, W, measured)
    for s in shapes:
        if s.reliable and s.name not in model.used and s.area > 30.0 and np.average(on[s.idx], weights=W[s.idx]) < 0.5:
            model.unexplained.append(s.name)
    return model, ""


def _bridge(cells: list[np.ndarray], inside: list[int], vote: dict[int, float]) -> list[int]:
    """Valt het profiel uiteen in stukken die elkaar hooguit in een hoekpunt raken, dan de cel erbij die ze verbindt (een
    buurcel van twee stukken, de meest gevulde): bij een ruim afgeronde buitenhoek (de buitenbocht van plaatwerk) ligt
    de cel van de scherpe hoek grotendeels buiten het onderdeel."""
    def key(P):
        return (round(float(P[0]), 5), round(float(P[1]), 5))

    edges = [{frozenset((key(c[i]), key(c[(i + 1) % len(c)]))) for i in range(len(c))} for c in cells]
    inside = list(inside)
    for _ in range(4):
        comp = {k: k for k in inside}  # stukken: cellen met een gedeelde zijde

        def root(k, comp=comp):
            while comp[k] != k:
                k = comp[k]
            return k

        for i in inside:
            for j in inside:
                if i < j and edges[i] & edges[j]:
                    comp[root(i)] = root(j)
        if len({root(k) for k in inside}) <= 1:
            break
        options = [k for k in range(len(cells)) if k not in comp and vote[k] > 0.1
                   and len({root(i) for i in inside if edges[i] & edges[k]}) >= 2]
        if not options:
            break
        inside.append(max(options, key=lambda k: vote[k]))
    return inside


def _fitting_radii(verts: np.ndarray, radii: dict[int, float]) -> dict[int, float]:
    """Alleen afrondingen die op hun zijden passen: langs elke zijde de raaklengtes van de twee hoeken samen niet
    langer dan de zijde (anders de kleinste weg)."""
    radii = dict(radii)
    n = len(verts)

    def tangent(i):
        a, b = verts[i] - verts[i - 1], verts[(i + 1) % n] - verts[i]
        turn = math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))
        return radii.get(i, 0.0) * math.tan(abs(turn) / 2)

    for i in range(n):
        j = (i + 1) % n
        while radii.get(i) and radii.get(j) is not None and tangent(i) + tangent(j) > np.linalg.norm(verts[j] - verts[i]):
            radii.pop(i if radii[i] <= radii[j] else j)
        if radii.get(i) and tangent(i) > np.linalg.norm(verts[j] - verts[i]):
            radii.pop(i)
    return radii


def _cap_from_mesh(mesh: Mesh, d: np.ndarray, t_end: float, sign: float, W: np.ndarray,
                   measured: np.ndarray) -> float:
    """Een eindvlak dat de vormherkenning miste: de gemeten hoekpunten aan dat uiteinde (binnen 1,5 mm) waarvan de
    normaal langs de as naar buiten wijst, gemiddeld langs de as. NaN als dat er te weinig zijn (minder dan 20 mm²)."""
    from .primitives import vertex_normals
    t = mesh.V @ d
    sel = measured & (np.abs(t - t_end) < CAP_MM) & ((vertex_normals(mesh) @ d) * sign > math.cos(math.radians(10.0)))
    if W[sel].sum() < 20.0:
        return float("nan")
    return float(np.average(t[sel], weights=W[sel]))


def _holes(model: Extruded, shapes: list[Shape], V: np.ndarray) -> list[Hole]:
    """De doorgaande gaten: een boring rondom loodrecht op de as (door een wand) of langs de as (de hele lengte)."""
    cos_t, sin_t = math.cos(math.radians(PARALLEL_DEG)), math.sin(math.radians(PARALLEL_DEG))
    poly = outline(model)
    out = []
    for s in shapes:
        if not (s.kind == "cilinder" and s.hole and s.reliable and s.coverage_deg >= 270.0):
            continue
        a = s.a if s.a[int(np.argmax(np.abs(s.a)))] > 0 else -s.a
        ts = (V[s.idx] - s.p) @ a
        span = float(np.percentile(ts, 98) - np.percentile(ts, 2))
        if abs(float(a @ model.d)) > cos_t:  # langs de as: door de hele lengte
            if span < THROUGH * model.length:
                continue
            p = s.p + float((model.o - s.p) @ model.d) * model.d
            out.append(Hole(p=p, a=model.d.copy(), t0=0.0, t1=model.length, diameter=2 * s.r, name=s.name))
        elif abs(float(a @ model.d)) < sin_t:  # loodrecht op de as: door een wand van het profiel
            q = s.p - model.o
            p2 = np.array([q @ model.u, q @ model.v])
            a2 = _unit(np.array([a @ model.u, a @ model.v]))
            k = int(np.argmax(np.abs(a2)))
            if abs(a2[k]) > cos_t:  # langs een as van het profiel
                a2 = np.sign(a2[k]) * np.eye(2)[k]
            wall = _wall(poly, p2, a2)  # waar de lijn van de as door het profiel gaat
            if wall is None or span < THROUGH * (wall[1] - wall[0]):
                continue
            a3 = _unit(a2[0] * model.u + a2[1] * model.v)
            p3 = model.o + p2[0] * model.u + p2[1] * model.v + float(q @ model.d) * model.d
            out.append(Hole(p=p3, a=a3, t0=wall[0], t1=wall[1], diameter=2 * s.r, name=s.name))
    return out


def _explained(model: Extruded, V: np.ndarray, W: np.ndarray, measured: np.ndarray) -> tuple[float, np.ndarray]:
    """Welk deel van het gemeten oppervlak binnen 0,5 mm van het model ligt (zijden, eindvlakken en gaten)."""
    q = V - model.o
    U, Vv, T = q @ model.u, q @ model.v, q @ model.d
    poly = outline(model)
    Q = np.column_stack([U, Vv])
    side = np.full(len(V), np.inf)
    for i in range(len(poly)):
        A, B = poly[i], poly[(i + 1) % len(poly)]
        AB = B - A
        w = np.clip(((Q - A) @ AB) / max(float(AB @ AB), 1e-12), 0.0, 1.0)
        side = np.minimum(side, np.linalg.norm(Q - (A + w[:, None] * AB), axis=1))
    within = (T > -EXPLAIN_MM) & (T < model.length + EXPLAIN_MM)
    inside2 = _inside(Q, poly, np.roll(poly, -1, axis=0))
    dist = np.where(within, side, np.inf)
    cap = np.minimum(np.abs(T), np.abs(T - model.length))
    dist = np.minimum(dist, np.where(inside2 | (side < EXPLAIN_MM), cap, np.inf))
    for h in model.holes:
        r = V - h.p
        t = r @ h.a
        rho = np.linalg.norm(r - np.outer(t, h.a), axis=1)
        dist = np.minimum(dist, np.where((t > h.t0 - EXPLAIN_MM) & (t < h.t1 + EXPLAIN_MM),
                                         np.abs(rho - h.diameter / 2), np.inf))
    on = dist < EXPLAIN_MM
    wm = W * measured
    return float((wm * on).sum() / max(wm.sum(), 1e-12)), on


def _hole_frame(h: Hole) -> tuple[np.ndarray, np.ndarray]:
    """Twee richtingen loodrecht op de as van een gat; bij een dwarsgat de eerste langs de as van de cilinder."""
    from .primitives import _basis
    if h.shaft_r > 0:
        e1 = _unit(h.shaft_a - float(h.shaft_a @ h.a) * h.a)
        return e1, np.cross(h.a, e1)
    return _basis(h.a)


def hole_rims(h: Hole, R: np.ndarray, t_pf: np.ndarray, n: int = 72) -> tuple[np.ndarray, np.ndarray]:
    """De twee randen van een doorgaand gat, in het matassenstelsel: bij een vlakke wand de cirkels op t0 en t1 langs
    de as; bij een dwarsgat door een cilinder (v0.25) de twee zadelvormige randen waar het gat de cilinder snijdt (een
    punt op straal r onder hoek θ ligt r · sin θ naast de as van de cilinder, dus ±√(R² − (r sin θ)²) langs het gat)."""
    e1, e2 = _hole_frame(h)
    th = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    r = h.diameter / 2
    ring = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    if h.shaft_r > 0:
        s_ = np.sqrt(np.clip(h.shaft_r ** 2 - (r * np.sin(th)) ** 2, 0.0, None))[:, None]
        rims = (h.p + r * ring + s_ * h.a, h.p + r * ring - s_ * h.a)
    else:
        rims = (h.p + h.t0 * h.a + r * ring, h.p + h.t1 * h.a + r * ring)
    return tuple((P - t_pf) @ R for P in rims)


def refine_hole(h: Hole, sil, gate_px: float = 3.0, max_change: float = 1.0) -> tuple[Hole, int] | None:
    """De diameter en de plaats van één gat op de silhouetten (zie refine_holes); een dwarsgat blijft door de as van
    zijn cilinder gaan. Geeft (het gat, het aantal foto's) of None."""
    from dataclasses import replace

    from scipy.optimize import least_squares

    from .calib import project
    from .turning import _inside_convex
    e1, e2 = _hole_frame(h)
    radial = h.shaft_r > 0

    def hole_at(x):
        return replace(h, p=h.p + x[0] * e1 + (0.0 if radial else x[1]) * e2, diameter=2 * abs(float(x[-1])))

    x0 = np.array([0.0, h.diameter / 2] if radial else [0.0, 0.0, h.diameter / 2])
    R0, R1 = hole_rims(hole_at(x0), sil.R, sil.t_pf)
    sets = []  # per foto de punten van elke rand die binnen de andere vallen, dicht bij een rand
    for j, pose in enumerate(sil.poses):
        uv0, z0 = project(R0, pose, sil.K)
        uv1, z1 = project(R1, pose, sil.K)
        if not (np.all(z0 > 0) and np.all(z1 > 0)):
            continue
        m0 = _inside_convex(uv0, uv1) & (np.abs(sil.distance(j, R0)) < gate_px)
        m1 = _inside_convex(uv1, uv0) & (np.abs(sil.distance(j, R1)) < gate_px)
        if m0.sum() + m1.sum() >= 8:
            sets.append((j, m0, m1))
    if sum(int(m0.sum() + m1.sum()) for _, m0, m1 in sets) < 40:
        return None

    def residuals(x):
        R0, R1 = hole_rims(hole_at(x), sil.R, sil.t_pf)
        return np.concatenate([np.concatenate([sil.distance(j, R0[m0]), sil.distance(j, R1[m1])])
                               for j, m0, m1 in sets])

    sol = least_squares(residuals, x0, loss="soft_l1", f_scale=0.5, max_nfev=60)
    if not sol.success or np.any(np.abs(sol.x - x0) > max_change):
        return None
    return replace(hole_at(sol.x), precise=True), len(sets)


def refine_holes(model: Extruded, sil, gate_px: float = 3.0, max_change: float = 1.0, log=None) -> Extruded:
    """De diameter en de plaats van de gaten op de silhouetten. Door een doorgaand gat zie je wat erachter ligt; is
    dat de mat, dan ligt in de foto een rand om het stuk dat door beide randen heen te zien is: de doorsnede van de
    twee geprojecteerde randen (twee ellipsen). Langs die doorsnede moet de gemeten afstand tot de rand 0 zijn:
    kleinste kwadraten (robuust) op de straal en de plaats van de as. Alleen punten die al dicht bij een rand liggen
    (zie je door het gat het onderdeel zelf, dan is daar geen rand). De mesh zelf maakt een gat te klein: ~0,25 mm."""
    from dataclasses import replace
    holes, moved = [], []
    for h in model.holes:
        res = refine_hole(h, sil, gate_px, max_change)
        holes.append(res[0] if res else h)
        if res:
            moved.append(f"{h.name} Ø {h.diameter:.3f} → {res[0].diameter:.3f} ({res[1]} foto's)")
    if log is not None and moved:
        log("extrusiedeel: gaten op de silhouetten: " + ", ".join(moved))
    return replace(model, holes=holes)


def _wall(poly: np.ndarray, p2: np.ndarray, a2: np.ndarray) -> tuple[float, float] | None:
    """Waar de lijn p2 + s · a2 door het profiel gaat, het stuk rond s = 0 (de wand): (s0, s1), of None."""
    hits = []
    for i in range(len(poly)):
        A, B = poly[i], poly[(i + 1) % len(poly)]
        M = np.array([a2, A - B]).T
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        s_, w = np.linalg.solve(M, A - p2)
        if 0.0 <= w <= 1.0:
            hits.append(float(s_))
    hits = sorted({round(h, 9) for h in hits})  # een hoekpunt telt maar één keer
    return next(((hits[k], hits[k + 1]) for k in range(0, len(hits) - 1, 2) if hits[k] <= 0.0 <= hits[k + 1]), None)


def _arc_at(a, m, b, fracs) -> list[tuple[float, float]]:
    """Punten op de boog door a, m en b, op de gegeven delen van de weg van a naar b."""
    pts = _arc(a, m, b, 1000)
    return [pts[min(999, max(0, round(f * 1000) - 1))] for f in fracs]


PROFILE_ROUNDS = 8  # v0.26: tot de fit stilstaat (was 2)


def refine_profile(model: Extruded, views, K: np.ndarray, R: np.ndarray, t_pf: np.ndarray, sil, gate_px: float = 3.0,
                   max_change: float = 1.5, log=None) -> Extruded:
    """Het profiel op de silhouetten (v0.24): de zijden die niet uit een gemeten vlak komen (de mesh rondt daar af,
    of er was geen vlak) en de stralen van de afrondingen (uit de mesh ~0,15 mm te klein). Punten op de randen van de
    twee eindvlakken die in een foto op de rand van het silhouet van het model vallen, moeten op de gemeten rand
    liggen: kleinste kwadraten (robuust) op de afstand tot de rand, met de vrije zijden en stralen als onbekenden. Een
    zijde uit een vlak (op een paar honderdste) blijft liggen."""
    from dataclasses import replace

    import cv2
    from scipy.optimize import least_squares

    from .calib import project
    from .freeform import _sample_image, signed_distance, silhouette
    from .masks import ViewMasks
    free_lines = [k for k, (ang, _) in enumerate(model.lines) if not model.from_plane[k] and _straight(ang) is not None]
    # v0.26: bij gebogen plaat volgt de binnenbocht de buitenbocht (om hetzelfde midden), niet andersom. Een holle hoek
    # is donker: het onderste deel van de binnenbocht lag in de foto's 1 px te ver naar buiten, en haar punten
    # veranderen maar 0,2 px per mm straal; die van de buitenbocht 0,4-0,7 px per mm, zonder scheefheid
    inner_of = {i: j for j, i in model.bends.items()}  # binnenbocht -> buitenbocht
    free_radii = sorted(i for i in model.radii if i not in inner_of)
    if not free_lines and not free_radii:
        return model
    n_l = len(free_lines)
    x0 = np.array([model.lines[k][1] for k in free_lines] + [model.radii[i] for i in free_radii], float)
    fracs = np.linspace(0.025, 0.975, 20)  # langs elk stuk van de rand
    # alleen de randen van de twee eindvlakken: daar loopt het silhouet van een prisma echt langs (een punt midden op
    # een zijvlak dat schuin langs de rand van het silhouet loopt, ligt er net binnen en trekt een straal krom)
    along = np.array([0.0, model.length])

    def unpack(x):
        lines = list(model.lines)
        for k, c in zip(free_lines, x[:n_l]):
            lines[k] = (lines[k][0], float(c))
        radii = dict(model.radii)
        for i, r in zip(free_radii, x[n_l:]):
            radii[i] = abs(float(r))
        return lines, concentric(np.array(profiel_uit_lijnen(lines, model.edges)), radii, inner_of)

    def pieces(x):
        lines, radii = unpack(x)
        return *profiel_met_afrondingen(profiel_uit_lijnen(lines, model.edges), radii), radii

    start0, stukken0, _ = pieces(x0)

    def samples(x):
        """De punten (matassenstelsel) en of ze op een gekoppelde binnenbocht liggen. Op een recht stuk blijven ze waar
        ze bij het begin lagen (alleen dwars op de lijn mee): anders schuiven ze mee als een straal verandert, en dat
        gaf de straal een schijnbare voorkeur (v0.26)."""
        start, stukken, radii = pieces(x)
        corners = [i for i in [*range(1, len(model.edges)), 0] for _ in range(2 if radii.get(i, 0.0) > 0 else 1)]
        same = len(stukken) == len(stukken0)
        pts, tied, cur, cur0 = [], [], start, start0
        for k, (st, i) in enumerate(zip(stukken, corners)):
            if st[0] == "lijn":
                a, b = np.array(cur), np.array(st[1])
                a0, b0 = (np.array(cur0), np.array(stukken0[k][1])) if same else (a, b)
                u = _unit(b - a)
                t = np.clip((a0 + fracs[:, None] * (b0 - a0) - a) @ u, 0.0, float(np.linalg.norm(b - a)))
                pts += list(a + t[:, None] * u)
                tied += [False] * len(fracs)
            else:
                pts += _arc_at(cur, st[1], st[2], fracs)
                tied += [i in inner_of] * len(fracs)
            cur, cur0 = st[-1], (stukken0[k][-1] if same else st[-1])
        P2 = np.array(pts, float)
        P3 = model.o + P2[:, 0, None] * model.u + P2[:, 1, None] * model.v
        P3 = (P3[None] + along[:, None, None] * model.d).reshape(-1, 3)
        return (P3 - t_pf) @ R, np.tile(tied, len(along))

    def select(x):
        """Welke punten op de rand van het silhouet van het model vallen (bij x), boven de mat en dicht bij een rand, en
        hun afstand tot die rand in het model zelf (een punt net binnen het silhouet, zoals bij een holle hoek waar
        het silhouet langs het zijvlak loopt, hoort ook in de foto net binnen de rand te liggen)."""
        lines, radii = unpack(x)
        mesh = surface_mesh(replace(model, lines=lines, radii=radii))
        mesh = Mesh((mesh.V - t_pf) @ R, mesh.F)
        P0, tied0 = samples(x)
        out = []
        for j, (pose, m) in enumerate(views):
            sil_mask = silhouette(mesh, pose, K, (m.fg.shape[1], m.fg.shape[0])).astype(np.uint8)
            band = cv2.dilate(sil_mask - cv2.erode(sil_mask, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8))
            uv, z = project(P0, pose, K)
            x_, y_ = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            inside = (z > 0) & (x_ >= 0) & (y_ >= 0) & (x_ < band.shape[1]) & (y_ < band.shape[0])
            on = np.zeros(len(P0), bool)
            on[inside] = band[y_[inside], x_[inside]] > 0
            # niet bij de mat (onder een buitenbocht staat een schaduwwig), en niet op een binnenbocht van gebogen
            # plaat: die volgt uit de buitenbocht
            on &= (P0[:, 2] > 2.0) & (np.abs(sil.distance(j, P0)) < gate_px) & ~tied0
            if on.sum() >= 5:
                own = signed_distance(ViewMasks(fg=sil_mask > 0, bg=sil_mask == 0, valid=m.valid, edge_bg=sil_mask == 0))
                out.append((j, on, _sample_image(own, uv[on])))
        return out

    x = x0
    for _ in range(PROFILE_ROUNDS):  # welke punten op de rand liggen, hangt van het profiel af: opnieuw kiezen
        sets = select(x)
        if sum(int(on.sum()) for _, on, _ in sets) < 50:
            return model

        def residuals(x, sets=sets):
            P, _ = samples(x)
            return np.concatenate([sil.distance(j, P[on]) - own for j, on, own in sets])

        sol = least_squares(residuals, x, loss="soft_l1", f_scale=0.5, diff_step=1e-4, max_nfev=80)
        if not sol.success or np.any(np.abs(sol.x - x0) > max_change):
            return model
        x, step = sol.x, float(np.max(np.abs(sol.x - x)))
        if step < 0.002:
            break
    lines, radii = unpack(sol.x)
    verts = np.array(profiel_uit_lijnen(lines, model.edges))
    if _area(verts) <= 0 or _fitting_radii(verts, radii).keys() != radii.keys():
        return model
    shift = verts.min(axis=0)  # de randen weer op 0: de oorsprong schuift mee
    lines = [(ang, c - float(np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))]) @ shift))
             for ang, c in lines]
    precise = [p or k in free_lines for k, p in enumerate(model.from_plane)]
    out = replace(model, o=model.o + shift[0] * model.u + shift[1] * model.v, lines=lines, radii=radii,
                  from_plane=precise, radii_precise=bool(free_radii) or model.radii_precise)
    if log is not None:
        names = line_names(out)
        changes = [f"{names[k] or 'rand'} {model.lines[k][1]:.3f} → {sol.x[n]:.3f}" for n, k in enumerate(free_lines)]
        changes += [f"R {model.radii[i]:.3f} → {radii[i]:.3f}" for i in sorted(model.radii)]
        log(f"extrusiedeel: profiel op de silhouetten: {', '.join(changes)} ({len(sets)} foto's, "
            f"{sum(int(on.sum()) for _, on, _ in sets)} punten)")
    return out


def concentric(verts: np.ndarray, radii: dict[int, float], bends: dict[int, int]) -> dict[int, float]:
    """De stralen, met elke buitenbocht om het midden van zijn binnenbocht: de afstand van dat midden tot de zijden van
    de buitenhoek (gemiddeld; bij gebogen plaat is dat binnenstraal + plaatdikte)."""
    radii = dict(radii)
    n = len(verts)
    for j, i in bends.items():
        if i in radii and j in radii:
            c = _fillet_center(verts, i, radii[i])
            radii[j] = 0.5 * (_line_dist(c, verts[j - 1], verts[j]) + _line_dist(c, verts[j], verts[(j + 1) % n]))
    return radii


def _fillet_center(verts: np.ndarray, i: int, r: float) -> np.ndarray:
    """Het midden van de afronding met straal r op hoekpunt i (zoals profiel_met_afrondingen het tekent)."""
    a = _unit(verts[i] - verts[i - 1])
    b = _unit(verts[(i + 1) % len(verts)] - verts[i])
    turn = math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))
    t1 = verts[i] - a * r * math.tan(abs(turn) / 2)
    return t1 + np.array([-a[1], a[0]]) * r * (1.0 if turn > 0 else -1.0)


def _line_dist(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    d = _unit(B - A)
    return abs(float((P - A)[0] * d[1] - (P - A)[1] * d[0]))


def add_bend_radii(model: Extruded, views, K: np.ndarray, R: np.ndarray, t_pf: np.ndarray, log=None) -> Extruded:
    """Gebogen plaatwerk (v0.23): de buitenbocht is concentrisch met de binnenbocht (straal binnen + plaatdikte), maar
    kijkt vaak naar de mat, zodat de stereo hem niet meet en de vormherkenning hem niet vindt. Bij een gefreesde beugel
    met een afgeronde binnenhoek is de buitenhoek juist scherp. Dus per holle afronding: is er een bolle hoek zonder
    afronding waarvan beide zijden even ver van haar midden liggen, dan beslissen de foto's (`freeform.prefer`): waar
    het model met en zonder die buitenbocht verschilt, zien ze daar onderdeel of mat?"""
    from dataclasses import replace

    from .freeform import prefer

    def mat_mesh(m):
        mesh = surface_mesh(m)
        return Mesh((mesh.V - t_pf) @ R, mesh.F)

    verts = np.array(model.vertices())
    n = len(verts)

    def left(k):
        a, b = verts[k] - verts[k - 1], verts[(k + 1) % n] - verts[k]
        return a[0] * b[1] - a[1] * b[0] > 0

    for i, r in sorted(model.radii.items()):
        if left(i):
            continue
        c = _fillet_center(verts, i, r)
        for j in range(n):
            if model.radii.get(j) or not left(j):
                continue
            d1 = _line_dist(c, verts[j - 1], verts[j])
            d2 = _line_dist(c, verts[j], verts[(j + 1) % n])
            if abs(d1 - d2) > FILLET_MM or min(d1, d2) < r + 0.5:
                continue
            radii = _fitting_radii(verts, {**model.radii, j: 0.5 * (d1 + d2)})
            if j not in radii:
                continue
            candidate = replace(model, radii=radii)
            sharp, bent = prefer(mat_mesh(model), mat_mesh(candidate), views, K)
            if log is not None:
                log(f"extrusiedeel: buitenbocht R {radii[j]:.2f} om het midden van de binnenbocht R {r:.2f}? de foto's: "
                    f"{bent} px voor, {sharp} px tegen")
            if bent >= 50 and bent > 2 * sharp:
                note = (f"de buitenbocht (R {radii[j]:.2f}) ligt om het midden van de binnenbocht, zoals bij gebogen "
                        "plaat (binnenstraal + plaatdikte); de foto's bevestigen hem")
                model = replace(candidate, notes=candidate.notes + [note], bends={**model.bends, j: i})
            break
    return model


MISSED_MIN_IOU = 0.5  # zo goed moet het voorspelde doorkijkje van een toegevoegd gat de mat in de foto's overlappen


def see_through_point(blobs, views, K: np.ndarray, R: np.ndarray, t_pf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Waar de foto's door het model heen kijken: het punt het dichtst bij de kijkstralen door het midden van de
    stukken mat, en de gemiddelde kijkrichting (beide in het assenstelsel van het onderdeel)."""
    A3, b3, look = np.zeros((3, 3)), np.zeros(3), np.zeros(3)
    for j, _, c in blobs:
        pose = views[j][0]
        ray = _unit(pose.R.T @ np.linalg.solve(K, [c[0], c[1], 1.0]))
        Pm = np.eye(3) - np.outer(ray, ray)
        A3 += Pm
        b3 += Pm @ pose.center
        look += ray if ray @ look >= 0 else -ray
    return R @ np.linalg.lstsq(A3, b3, rcond=None)[0] + t_pf, _unit(R @ look)


def best_lens(blobs, views, K: np.ndarray, R: np.ndarray, t_pf: np.ndarray, hole_at, r_max: float,
              dims: int = 2) -> tuple[float, np.ndarray, float]:
    """De plaats (`dims` verschuivingen) en de straal waarbij het doorkijkje van een gat (`hole_at(verschuiving,
    straal)`: de doorsnede van zijn twee geprojecteerde randen) de stukken mat in de foto's het best overlapt (IoU):
    grof (om de mm, de straal om de halve mm) en dan fijner. Geeft (IoU, verschuiving, straal)."""
    import itertools

    import cv2

    from .calib import project
    crops = []
    for j, blob, _ in blobs:
        ys, xs = np.nonzero(blob)
        x0, y0 = max(int(xs.min()) - 60, 0), max(int(ys.min()) - 60, 0)
        crops.append((views[j][0], x0, y0, blob[y0:int(ys.max()) + 61, x0:int(xs.max()) + 61]))

    def score(off, r):
        rims = hole_rims(hole_at(off, r), R, t_pf)
        ious = []
        for pose, x0, y0, b in crops:
            masks = []
            for rim in rims:
                uv, z = project(rim, pose, K)
                if not np.all(z > 0):
                    return 0.0
                img = np.zeros(b.shape, np.uint8)
                cv2.fillConvexPoly(img, np.round((uv - [x0, y0]) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
                masks.append(img.astype(bool))
            lens = masks[0] & masks[1]
            union = np.count_nonzero(lens | b)
            ious.append(np.count_nonzero(lens & b) / union if union else 0.0)
        return float(np.mean(ious))

    best = (0.0, np.zeros(2), 1.5)
    grids = [(np.arange(-4.0, 4.01, 1.0), np.arange(1.0, r_max + 1e-9, 0.5))]
    for step_o, step_r in ((None, None), (0.25, 0.125), (0.05, 0.025)):  # grof, dan fijner rond het beste
        if step_o is not None:
            grids = [(best[1][:, None] + step_o * np.arange(-4, 5), best[2] + step_r * np.arange(-4, 5))]
        offs, radii = grids[0]
        axes = [offs[0] if offs.ndim > 1 else offs, offs[1] if offs.ndim > 1 else offs][:dims]
        for r in radii:
            if r <= 0.5:
                continue
            for o in itertools.product(*axes):
                off = np.array(list(o) + [0.0] * (2 - dims))
                sc = score(off, r)
                if sc > best[0]:
                    best = (sc, off, float(r))
    return best


def add_missed_hole(model: Extruded, views, K: np.ndarray, R: np.ndarray, t_pf: np.ndarray, sil,
                    log=None) -> Extruded:
    """Een gat dat de vrije vorm niet herkende (v0.22): zien de foto's door het model heen de mat (in minstens twee
    foto's, `freeform.see_through_blobs`), dan zit daar een gat. Waar ongeveer: het punt het dichtst bij de kijkstralen
    door het midden van die stukken. Het gat gaat door de dunste wand op die plek (langs een as van het profiel, of
    langs de extrusie). De diameter en de plaats: eerst grof gezocht, zo dat het doorkijkje dat het gat voorspelt (de
    doorsnede van zijn twee geprojecteerde randcirkels) die stukken mat zo goed mogelijk overlapt (IoU), dan op de
    silhouetten gefit (`refine_hole`). Alleen als het doorkijkje dan genoeg overlapt (IoU 0,5)."""
    from dataclasses import replace

    from .freeform import see_through_blobs
    mesh = surface_mesh(model)
    blobs = see_through_blobs(Mesh((mesh.V - t_pf) @ R, mesh.F), views, K)
    if len(blobs) < 2:
        return model
    X, _ = see_through_point(blobs, views, K, R, t_pf)
    q = X - model.o
    p2, T = np.array([q @ model.u, q @ model.v]), float(q @ model.d)
    poly = outline(model)
    if not (0.0 < T < model.length) or not _inside(p2[None], poly, np.roll(poly, -1, axis=0))[0]:
        return model
    walls = []  # (dikte, as in 3D, s0, s1, de breedte van de wand loodrecht erop)
    for k, e3 in ((0, model.u), (1, model.v)):
        w = _wall(poly, p2, np.eye(2)[k])
        other = _wall(poly, p2, np.eye(2)[1 - k])
        if w and other:
            walls.append((w[1] - w[0], e3, w[0], w[1], min(other[1] - other[0], model.length)))
    walls.append((model.length, model.d, -T, model.length - T, min(w[0] for w in walls) if walls else 0.0))
    thick, a, s0, s1, room = min(walls, key=lambda w: w[0])
    if room < 2.0:
        return model
    perp = [e for e in (model.u, model.v, model.d) if abs(float(e @ a)) < 0.5]

    def hole_at(off, r):
        return Hole(p=X + off[0] * perp[0] + off[1] * perp[1], a=a.copy(), t0=s0, t1=s1, diameter=2 * r,
                    name=f"gat (toegevoegd) {len(model.holes) + 1}")

    sc, off, r = best_lens(blobs, views, K, R, t_pf, hole_at, min(15.0, 0.5 * room - 0.5))
    if sc < MISSED_MIN_IOU:
        if log is not None:
            log(f"extrusiedeel: geen gat gevonden waar de foto's door het model heen kijken (beste IoU {sc:.2f})")
        return model
    hole = hole_at(off, r)
    fitted = refine_hole(hole, sil)
    if fitted:
        hole = fitted[0]
    if log is not None:
        log(f"extrusiedeel: gat toegevoegd waar de foto's door het model heen kijken: Ø {hole.diameter:.3f} door een "
            f"wand van {thick:.1f} mm (doorkijkje IoU {sc:.2f} in {len(blobs)} foto's"
            + (", op de silhouetten gefit)" if hole.precise else ")"))
    note = (f"gat {len(model.holes) + 1} herkende de vrije vorm niet: toegevoegd waar de foto's door het model heen "
            "de mat zien")
    return replace(model, holes=model.holes + [hole], notes=model.notes + [note])


# ----------------------------------------------------------------------------- maten, model en script

def _axis_name(e: np.ndarray, fallback: str) -> str:
    from .primitives import axis_label
    ax = axis_label(e)
    return ax.lower() if ax else fallback


def _straight(angle: float) -> int | None:
    """0..3 als de lijn langs een as van het profiel ligt (normaal +u, +v, -u, -v), anders None."""
    k = round(angle / 90.0)
    return k % 4 if abs(angle - 90.0 * k) < 1e-6 else None


def line_names(model: Extruded) -> list[str | None]:
    """Per lijn de naam van zijn maat: de plaats langs u of v ('x 2': de tweede lijn langs X vanaf de rand), of
    'schuin k' voor een schuine lijn; None voor de randen op 0 (de oorsprong)."""
    pos = {"u": [], "v": []}
    names: list[str | None] = [None] * len(model.lines)
    n_oblique = 0
    for k, (ang, c) in enumerate(model.lines):
        q = _straight(ang)
        if q is None:
            n_oblique += 1
            names[k] = f"schuin {n_oblique}"
        elif abs(c) > 1e-6:
            pos["u" if q in (0, 2) else "v"].append((c if q in (0, 1) else -c, k))
    for key, axis in (("u", model.u), ("v", model.v)):
        for i, (_, k) in enumerate(sorted(pos[key])):
            names[k] = f"{_axis_name(axis, key)} {i + 1}"
    return names


def hole_coords(model: Extruded, h: Hole) -> list[tuple[str, float, np.ndarray]]:
    """De plaats van een gat: langs de twee assen (u, v of de as van de extrusie) loodrecht op zijn as, vanaf de
    oorsprong. (naam, waarde, richting)."""
    out = []
    for e, fallback in ((model.u, "u"), (model.v, "v"), (model.d, "t")):
        if abs(float(e @ h.a)) < 0.5:
            out.append((_axis_name(e, fallback), float((h.p - model.o) @ e), e))
    return out


def u95_extruded(kind: str, value: float, h: float, precise: bool = True) -> float:
    """Indicatieve U95 (mm): de plaats van een lijn of de lengte uit vlakken (zoals de grenzen van een draaideel: een
    vlak volgt uit al zijn punten samen), +0,5 mm als een kant niet uit een vlak komt; de diameter van een gat (uit de
    mesh zoals in v0.18, of op de silhouetten gefit: `precise`)."""
    if kind == "gat":
        return (0.1 + 0.2 * h + 0.003 * value) if precise else (0.2 + 0.4 * h + 0.005 * value)
    return 0.1 + 0.2 * h + 0.002 * value + (0.0 if precise else 0.5)


def measure(model: Extruded, h: float, threshold: float = 0.8, imperial: bool = False) -> tuple[Extruded, list]:
    """Snapt de plaats van de lijnen van het profiel, de lengte, en per gat de diameter en de plaats. Geeft het
    gesnapte model en per maat een Snap."""
    from dataclasses import replace

    from .primitives import u95 as u95_shape
    from .snapping import length_candidates, radius_candidates, snap
    snaps = []

    def do(name: str, value: float, u: float, free: bool = False, cands=None) -> float:
        cands = cands if cands is not None else [] if free else length_candidates(value, imperial)
        s = snap(name, value, u / 2.0, cands, threshold=threshold)
        snaps.append(s)
        return s.value

    lines = list(model.lines)
    for k, name in enumerate(line_names(model)):
        if name is None:
            continue
        ang, c = model.lines[k]
        q = _straight(ang)
        if q is None:  # een schuine lijn: hoek en afstand zoals gemeten
            do(f"{name} hoek", ang, 1.0, free=True)
            do(name, c, u95_extruded("plaats", abs(c), h, model.from_plane[k]), free=True)
            continue
        pos = c if q in (0, 1) else -c
        new = do(name, pos, u95_extruded("plaats", pos, h, model.from_plane[k]))
        lines[k] = (ang, new if q in (0, 1) else -new)
    length = do("lengte", model.length, u95_extruded("plaats", model.length, h, all(model.cap_from_plane)))
    radii = {i: do(f"R {k + 1}", r, (0.1 + 0.2 * h + 0.01 * r) if model.radii_precise else u95_shape(" R", r, h),
                   cands=radius_candidates(r))  # uit de mesh: zoals een afronding in v0.18
             for k, (i, r) in enumerate(sorted(model.radii.items()))}
    holes = []
    for i, hole in enumerate(model.holes):
        dia = do(f"gat {i + 1} Ø", hole.diameter, u95_extruded("gat", hole.diameter, h, hole.precise))
        coords = hole_coords(model, hole)
        p = hole.p
        if len(coords) == 2:  # langs een as: de plaats in de twee andere richtingen gesnapt
            p = model.o + float((hole.p - model.o) @ hole.a) * hole.a
            for name, value, e in coords:
                p = p + do(f"gat {i + 1} {name}", value, u95_extruded("plaats", abs(value), h)) * e
        holes.append(replace(hole, p=p, diameter=dia))
    verts = np.array(profiel_uit_lijnen(lines, model.edges))
    for j, i in sorted(model.bends.items()):  # een buitenbocht: om het midden van de binnenbocht
        name = f"R {sorted(model.radii).index(j) + 1}"
        r_tied = concentric(verts, radii, {j: i})[j]
        s_in = next(s for s in snaps if s.name == f"R {sorted(model.radii).index(i) + 1}")
        snaps = [s if s.name != name else replace(s, value=r_tied, snapped=s_in.snapped, reason=(
            f"om het midden van de binnenbocht: binnenstraal + plaatdikte, {r_tied:g}")) for s in snaps]
        radii[j] = r_tied
    out = replace(model, lines=lines, length=length, holes=holes, radii=_fitting_radii(verts, radii))
    if _area(np.array(out.vertices())) <= 0 or abs(_area(np.array(out.vertices())) / _area(np.array(model.vertices()))
                                                   - 1.0) > 0.2:
        return model, snaps  # snappen zou het profiel omklappen: het ongesnapte model
    return out, snaps


def dimensions(model: Extruded, snaps: list) -> list[dict]:
    """De maten voor het rapport, in de volgorde van het snappen."""
    def reason(s) -> str:
        if s.name == "lengte":
            return f"lengte langs {_axis_name(model.d, 'de as').upper()}, van eindvlak tot eindvlak: {s.reason}"
        if s.name.startswith("gat "):
            return s.reason
        if s.name.startswith("R "):
            return f"afronding van een hoek van het profiel: {s.reason}"
        return f"lijn van het profiel, vanaf de rand op 0: {s.reason}"

    return [{"name": s.name, "measured": round(float(s.measured), 3), "value": round(float(s.value), 3),
             "u95": round(float(s.u95), 3), "sigma": round(float(s.u95) / 2, 4), "snapped": bool(s.snapped),
             "reason": reason(s)} for s in snaps]


def text(model: Extruded) -> str:
    def mm(v: float) -> str:
        return f"{round(float(v), 2):g}"

    P = np.array(model.vertices())
    w, hgt = np.ptp(P, axis=0)
    holes = ", ".join(f"Ø {mm(h.diameter)}" for h in model.holes)
    radii = ", ".join(f"R {mm(r)}" for _, r in sorted(model.radii.items()))
    return (f"profiel met {len(model.edges)} zijden, {mm(w)} x {mm(hgt)} mm, {model.orientation()} over "
            f"{mm(model.length)} mm"
            + (f", {len(model.radii)} afronding{'en' if len(model.radii) > 1 else ''} ({radii})" if model.radii else "")
            + (f", {len(model.holes)} gat{'en' if len(model.holes) > 1 else ''} ({holes})" if model.holes else ""))


HOLE_MARGIN = 0.5  # een gat loopt zoveel voorbij de wand (anders blijft er door afronding een vliesje staan)


def build(model: Extruded):
    """Het CadQuery-solid: het profiel in het vlak door o, uitgetrokken langs d, met de gaten eruit."""
    import cadquery as cq
    n_p = np.cross(model.u, model.v)  # de normaal van het werkvlak (de lokale y is dan v)
    plane = cq.Plane(origin=tuple(map(float, model.o)), xDir=tuple(map(float, model.u)), normal=tuple(map(float, n_p)))
    dist = model.length if float(n_p @ model.d) > 0 else -model.length
    start, stukken = profiel_met_afrondingen(model.vertices(), model.radii)
    wp = cq.Workplane(plane).moveTo(*start)
    for stuk in stukken:
        wp = wp.lineTo(*stuk[1]) if stuk[0] == "lijn" else wp.threePointArc(stuk[1], stuk[2])
    solid = wp.close().extrude(dist)
    for h in model.holes:
        start = h.p + (h.t0 - HOLE_MARGIN) * h.a
        cyl = cq.Solid.makeCylinder(h.diameter / 2, h.t1 - h.t0 + 2 * HOLE_MARGIN, cq.Vector(*map(float, start)),
                                    cq.Vector(*map(float, h.a)))
        solid = solid.cut(cq.Workplane().add(cyl))
    return solid


def surface_mesh(model: Extruded) -> Mesh:
    from .render import tessellate
    V, F = tessellate(build(model), 0.02, 0.1)
    return Mesh(V, F)


def script(model: Extruded, snaps: list, meta: dict | None = None) -> str:
    """Leesbaar CadQuery-script met benoemde maten; levert hetzelfde model als build()."""
    import inspect
    from datetime import date

    from . import __version__
    meta = meta or {}
    by = {s.name: s for s in snaps}

    def f(v: float) -> str:
        v = 0.0 if abs(v) < 5e-4 else float(v)
        s = f"{v:.4f}".rstrip("0").rstrip(".")
        return s if "." in s else s + ".0"

    def var(name: str) -> str:
        return name.replace(" Ø", "_d").replace(" ", "")

    def note(name: str) -> str:
        s = by.get(name)
        return f"  # gemeten {s.measured:.3f} ± {s.u95:.3f} (U95) — {s.reason}" if s else ""

    names = line_names(model)
    out = [
        '"""Cam-to-CAD — extrusiedeel, parametrisch model (CadQuery).',
        "",
        f"Gegenereerd door camtocad {__version__} op {date.today().isoformat()}"
        + (f" uit scan '{''.join(c if c.isalnum() or c in ' .,()+-_' else '_' for c in str(meta['scan']))[:80]}'"
           if meta.get("scan") else "") + ".",
        "Eenheden: mm. Het profiel ligt in het vlak door 'oorsprong' met de assen 'u' en 'v'; elke zijde ligt op een",
        "lijn (hoek van de normaal naar buiten, afstand vanaf de oorsprong). De plaats van een lijn langs u of v telt",
        "vanaf de rand op 0. Per maat: ontwerpwaarde, met in het commentaar de gemeten waarde, U95 en de reden.",
        '"""',
        "import math",
        "",
        "import cadquery as cq",
        "",
        "# --- Maten ---",
    ]
    exprs = []
    for k, (ang, c) in enumerate(model.lines):
        name, q = names[k], _straight(ang)
        if name is None:
            exprs.append(f"({f(ang)}, 0.0)")
        elif q is None:
            out.append(f"{var(name)} = {f(c)}{note(name)}")
            out.append(f"{var(name)}_hoek = {f(ang)}{note(name + ' hoek')}")
            exprs.append(f"({var(name)}_hoek, {var(name)})")
        else:
            out.append(f"{var(name)} = {f(c if q in (0, 1) else -c)}{note(name)}")
            exprs.append(f"({f(ang)}, {'' if q in (0, 1) else '-'}{var(name)})")
    out.append(f"lengte = {f(model.length)}{note('lengte')}")
    radii = []
    for k, (i, r) in enumerate(sorted(model.radii.items())):
        out.append(f"R{k + 1} = {f(r)}{note(f'R {k + 1}')}")
        radii.append(f"{i}: R{k + 1}")
    holes = []
    for i, h in enumerate(model.holes):
        out.append(f"gat{i + 1}_d = {f(h.diameter)}{note(f'gat {i + 1} Ø')}")
        coords = hole_coords(model, h)
        parts = []
        if len(coords) == 2:
            for name, value, e in coords:
                vn = f"gat{i + 1}_{name}"
                out.append(f"{vn} = {f(value)}{note(f'gat {i + 1} {name}')}")
                parts.append(f"({vn}, {_vec(e, f)})")
            along = float((h.p - model.o) @ h.a) + h.t0 - HOLE_MARGIN
        else:  # een schuin gat: zijn punt zoals gemeten
            parts.append(f"(1.0, {_vec(h.p - model.o - float((h.p - model.o) @ h.a) * h.a, f)})")
            along = float((h.p - model.o) @ h.a) + h.t0 - HOLE_MARGIN
        parts.append(f"({f(along)}, {_vec(h.a, f)})")
        holes.append((f"gat{i + 1}_d", ", ".join(parts), h.t1 - h.t0 + 2 * HOLE_MARGIN, _vec(h.a, f)))
    n_p = np.cross(model.u, model.v)
    sign = "" if float(n_p @ model.d) > 0 else "-"
    out += [
        "",
        "# Het profielvlak, in het assenstelsel van het onderdeel (de mat op z = 0)",
        "oorsprong = " + _vec(model.o, f),
        "u = " + _vec(model.u, f),
        "v = " + _vec(model.v, f),
        "normaal = " + _vec(n_p, f) + "  # u x v; de extrusie loopt " + ("mee" if not sign else "tegen deze richting in"),
        "lijnen = [" + ", ".join(exprs) + "]",
        "zijden = " + str(list(model.edges)) + "  # per zijde van het profiel (tegen de klok in) zijn lijn",
        "stralen = {" + ", ".join(radii) + "}  # per hoekpunt van het profiel de straal van zijn afronding",
        "",
        "",
        "# --- Bouwfuncties (identiek aan camtocad.extrusion) ---",
        inspect.getsource(profiel_uit_lijnen).strip(),
        "",
        "",
        inspect.getsource(profiel_met_afrondingen).strip(),
        "",
        "",
        "def punt(*delen):",
        "    return cq.Vector(*oorsprong) + sum((cq.Vector(*d) * s for s, d in delen), cq.Vector(0, 0, 0))",
        "",
        "",
        "# --- Model ---",
        "vlak = cq.Plane(origin=oorsprong, xDir=u, normal=normaal)",
        "begin, stukken = profiel_met_afrondingen(profiel_uit_lijnen(lijnen, zijden), stralen)",
        "rand = cq.Workplane(vlak).moveTo(*begin)",
        "for stuk in stukken:",
        "    rand = rand.lineTo(*stuk[1]) if stuk[0] == \"lijn\" else rand.threePointArc(stuk[1], stuk[2])",
        f"model = rand.close().extrude({sign}lengte)",
    ]
    for dia, parts, depth, a in holes:
        out.append(f"model = model.cut(cq.Workplane().add(cq.Solid.makeCylinder({dia} / 2, {f(depth)}, punt({parts}), "
                   f"cq.Vector(*{a}))))")
    out += [
        "",
        "",
        'if __name__ == "__main__":',
        '    cq.exporters.export(model, "model.step")',
        '    print("model.step geschreven")',
        "",
    ]
    return "\n".join(out)


def _vec(e: np.ndarray, f) -> str:
    return "(" + ", ".join(f(float(x)) for x in e) + ")"
