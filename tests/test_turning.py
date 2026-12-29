"""Draaidelen (v0.19, V18): een onderdeel dat om een as gedraaid is, uit de vrije vorm als parametrisch model."""

import itertools
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from sdfmesh import box, cylinder, exact_views, sdf_mesh

from camtocad import primitives, turning


def stepped_shaft(P):
    """Liggend, op de kraag: Ø14 x 25, kraag Ø30 x 10, Ø20 x 40, de as langs X op (y 20, z 15). De dunne trappen
    lopen door in de kraag (anders blijft er waar ze elkaar raken een wand binnenin staan)."""
    parts = [cylinder(P, (0, 20, 15), (1, 0, 0), r, t0, t1) for r, t0, t1 in ((7, 5, 35), (15, 30, 40), (10, 35, 80))]
    return np.maximum.reduce(parts)


def detect(fn, lo, hi, hidden_below=None):
    """Mesh, vormen en draaideel; `hidden_below`: wat onder deze hoogte ligt, ziet de stereo niet (een liggende as)."""
    mesh = sdf_mesh(fn, lo, hi)
    stereo = np.ones(len(mesh.V), bool) if hidden_below is None else mesh.V[:, 2] > hidden_below
    shapes = primitives.detect(mesh, stereo=stereo)
    return mesh, shapes, *turning.detect(mesh, shapes, stereo=stereo)


@pytest.fixture(scope="module")
def shaft():
    return detect(stepped_shaft, (2, 2, -3), (83, 38, 33), hidden_below=8.0)


def test_a_lying_stepped_shaft(shaft):
    """Drie trappen op één as langs X: diameters, grenzen vanaf de begin-kant en de totale lengte, binnen een paar
    honderdste; gesnapt precies op de ontwerpmaten."""
    _, _, model, why = shaft
    assert model is not None, why
    assert model.diameters == pytest.approx([14.0, 30.0, 20.0], abs=0.1)
    assert model.stations == pytest.approx([0.0, 25.0, 35.0, 75.0], abs=0.15)
    assert all(model.from_plane) and not model.chamfers and not model.rounds and not model.fillets and model.bore == 0
    assert abs(model.a @ [1.0, 0.0, 0.0]) == pytest.approx(1.0) and model.p[1:] == pytest.approx([20.0, 15.0], abs=0.1)
    assert model.explained > 0.95 and model.orientation() == "liggend (as langs X)"
    snapped, snaps = turning.measure(model, h=0.5)
    assert snapped.diameters == [14.0, 30.0, 20.0] and snapped.stations == [0.0, 25.0, 35.0, 75.0]
    dims = {d["name"]: d for d in turning.dimensions(snapped, snaps)}
    assert [dims[f"lengte {k}"]["value"] for k in (1, 2, 3)] == [25.0, 10.0, 40.0]
    assert dims["totale lengte"]["value"] == 75.0 and all(d["snapped"] for d in dims.values())


def test_the_solid_and_the_script_agree(shaft, tmp_path):
    """Het solid heeft het volume van de ware as; het gegenereerde script levert hetzelfde model; de mesh van het
    rondgedraaide profiel is gesloten en naar buiten gericht."""
    pytest.importorskip("cadquery")
    _, _, model, _ = shaft
    snapped, snaps = turning.measure(model, h=0.5)
    true_volume = math.pi * (7 ** 2 * 25 + 15 ** 2 * 10 + 10 ** 2 * 40)
    solid = turning.build(snapped)
    assert solid.val().Volume() == pytest.approx(true_volume, rel=1e-3)
    text = turning.script(snapped, snaps, {"scan": "as"})
    ns: dict = {}
    exec(compile(text, "model.py", "exec"), ns)  # noqa: S102 - ons eigen, net gegenereerde script
    assert ns["model"].val().Volume() == pytest.approx(solid.val().Volume(), rel=1e-6)
    assert ns["model"].val().BoundingBox().xmin == pytest.approx(solid.val().BoundingBox().xmin, abs=1e-4)
    assert "d2 = 30.0  # gemeten" in text and "lengte = 75.0" in text
    mesh = turning.surface_mesh(snapped)
    assert mesh.volume() == pytest.approx(true_volume, rel=0.01)


def test_an_upright_part_with_a_chamfer():
    """Staand: voet Ø30 x 8 met een pen Ø16 erop tot 30 mm hoog, bovenaan een faas van 2 mm onder 45°."""
    def fn(P):
        radial = np.linalg.norm(P[..., :2] - [25.0, 25.0], axis=-1)
        pin = np.minimum(cylinder(P, (25, 25, 0), (0, 0, 1), 8.0, 0, 30), (36.0 - radial - P[..., 2]) / math.sqrt(2))
        return np.maximum(cylinder(P, (25, 25, 0), (0, 0, 1), 15.0, 0, 8), pin)

    _, _, model, why = detect(fn, (7, 7, -3), (43, 43, 33))
    assert model is not None, why
    assert model.orientation() == "staand (as langs Z)"
    assert model.diameters == pytest.approx([30.0, 16.0], abs=0.15)
    assert model.stations == pytest.approx([0.0, 8.0, 30.0], abs=0.2)
    (i, (length, depth)), = model.chamfers.items()
    assert i == 2 and length == pytest.approx(2.0, abs=0.3) and depth == pytest.approx(2.0, abs=0.3)
    snapped, snaps = turning.measure(model, h=0.5)
    assert snapped.chamfers[2] == pytest.approx((2.0, 2.0), abs=0.15) and "faas eind" in {s.name for s in snaps}
    assert snapped.diameters == [30.0, 16.0] and snapped.stations == [0.0, 8.0, 30.0]


def test_chamfers_on_the_shoulders_of_a_collar():
    """v0.27: de kraag van de liggende as met een faas van 1,5 mm onder 45° op beide buitenranden. De schouders blijven
    op hun vlakken, de fazen komen op die grenzen (op de hoek van de kraag) en worden gesnapt op 1,5."""
    pytest.importorskip("cadquery")

    def fn(P):
        rho = np.linalg.norm(P[..., 1:] - [20.0, 15.0], axis=-1)
        collar = np.minimum.reduce([cylinder(P, (0, 20, 15), (1, 0, 0), 15.0, 30, 40),
                                    (13.5 + (P[..., 0] - 30.0) - rho) / math.sqrt(2),
                                    (13.5 + (40.0 - P[..., 0]) - rho) / math.sqrt(2)])
        return np.maximum.reduce([cylinder(P, (0, 20, 15), (1, 0, 0), 7.0, 5, 35), collar,
                                  cylinder(P, (0, 20, 15), (1, 0, 0), 10.0, 35, 80)])

    _, _, model, why = detect(fn, (2, 2, -3), (83, 38, 33), hidden_below=8.0)
    assert model is not None, why
    assert model.stations == pytest.approx([0.0, 25.0, 35.0, 75.0], abs=0.15) and all(model.from_plane)
    assert sorted(model.chamfers) == [1, 2], model.chamfers
    assert all(c == pytest.approx((1.5, 1.5), abs=0.3) for c in model.chamfers.values()), model.chamfers
    snapped, snaps = turning.measure(model, h=0.5)
    assert snapped.chamfers == {1: (1.5, 1.5), 2: (1.5, 1.5)}
    assert {"faas grens 1", "faas grens 2"} <= {s.name for s in snaps}
    truth = math.pi * (7 ** 2 * 25 + 15 ** 2 * 10 + 10 ** 2 * 40) - 2 * 2 * math.pi * 14.5 * 1.5 ** 2 / 2
    assert turning.build(snapped).val().Volume() == pytest.approx(truth, rel=1e-3)


def test_a_round_collar_edge_and_a_fillet_in_the_corner():
    """v0.28: de kraag met een ronde rand R2 bij de schouder naar Ø14, en een holle afronding R2 in de binnenhoek bij
    Ø20. Allebei als boog in het profiel (geen faas), gesnapt op 2; het solid (met echte bogen) en model.py hebben het
    volume van de ware as, en de scherpe getrapte as krijgt er geen."""
    pytest.importorskip("cadquery")

    def fn(P):
        x = P[..., 0]
        rho = np.linalg.norm(P[..., 1:] - [20.0, 15.0], axis=-1)
        collar = np.minimum(cylinder(P, (0, 20, 15), (1, 0, 0), 15.0, 30, 40),
                            np.maximum.reduce([2.0 - np.hypot(x - 32.0, rho - 13.0), x - 32.0, 13.0 - rho]))
        fillet = np.minimum.reduce([x - 39.5, 42.0 - x, rho - 9.5, 12.0 - rho, np.hypot(x - 42.0, rho - 12.0) - 2.0])
        return np.maximum.reduce([cylinder(P, (0, 20, 15), (1, 0, 0), 7.0, 5, 35), collar,
                                  cylinder(P, (0, 20, 15), (1, 0, 0), 10.0, 35, 80), fillet])

    _, _, model, why = detect(fn, (2, 2, -3), (83, 38, 33), hidden_below=8.0)
    assert model is not None, why
    assert model.stations == pytest.approx([0.0, 25.0, 35.0, 75.0], abs=0.15) and not model.chamfers
    assert sorted(model.rounds) == [1] and sorted(model.fillets) == [2], (model.rounds, model.fillets)
    assert model.rounds[1] == pytest.approx(2.0, abs=0.2) and model.fillets[2] == pytest.approx(2.0, abs=0.2)
    snapped, snaps = turning.measure(model, h=0.5)
    assert snapped.rounds == {1: 2.0} and snapped.fillets == {2: 2.0}
    assert {"afronding grens 1", "holle afronding grens 2"} <= {s.name for s in snaps}
    corner = 4 - math.pi  # het hoekstuk bij R2: een vierkant 2 x 2 min een kwartcirkel, met zijn zwaartepunt op c
    c = (4 - math.pi * (2 - 8 / (3 * math.pi))) / corner  # van de hoek (langs beide kanten)
    truth = (math.pi * (7 ** 2 * 25 + 15 ** 2 * 10 + 10 ** 2 * 40) - 2 * math.pi * (15 - c) * corner
             + 2 * math.pi * (10 + c) * corner)
    assert turning.build(snapped).val().Volume() == pytest.approx(truth, rel=1e-4)
    text = turning.script(snapped, snaps)
    ns: dict = {}
    exec(compile(text, "model.py", "exec"), ns)  # noqa: S102
    assert ns["model"].val().Volume() == pytest.approx(truth, rel=1e-4)
    assert "afronding_grens1 = 2.0" in text and "holle_afronding_grens2 = 2.0" in text


def test_a_plain_pin():
    _, _, model, why = detect(lambda P: cylinder(P, (0, 15, 6), (1, 0, 0), 6.0, 5, 45), (2, 6, -3), (48, 24, 15),
                              hidden_below=3.0)
    assert model is not None, why
    assert model.diameters == pytest.approx([12.0], abs=0.1) and model.length == pytest.approx(40.0, abs=0.15)


def test_parts_that_are_not_turned():
    """Een plaat met een gat heeft geen cilinder rondom; een as met een afgevlakte kant (een D-as) wordt niet door
    een rondgedraaid profiel verklaard."""
    _, _, model, why = detect(lambda P: np.minimum(box(P, (0, 0, 0), (40, 30, 8)),
                                                   -cylinder(P, (20, 15, 0), (0, 0, 1), 5.0, -5, 20)),
                              (-3, -3, -3), (43, 33, 11))
    assert model is None and why == "geen cilinder rondom"
    _, _, model, why = detect(lambda P: np.minimum(cylinder(P, (0, 15, 10), (1, 0, 0), 10.0, 5, 55),
                                                   22.0 - P[..., 1]), (2, 2, -3), (58, 28, 23), hidden_below=4.0)
    assert model is None and "verklaart" in why, why


@pytest.mark.slow
@pytest.mark.stress
def test_a_turned_part_from_photos(tmp_path):
    """Van begin tot eind: de liggende as met textuur (32 foto's in plaats van 46, sneller) wordt een draaideel. Elke
    maat ligt binnen zijn U95, wat gesnapt is, staat precies op de ontwerpmaat, en de lengtes zijn gesnapt; model.step,
    model.py en de scan als mesh zijn er, en het script levert hetzelfde solid."""
    from camtocad import stresstest
    cq = pytest.importorskip("cadquery")
    cfg = dict(stresstest.SCENARIOS["vrij_as"], rings=((35.0, 12), (55.0, 10), (72.0, 6)), top_views=4)
    summary = stresstest.run("vrij_as", tmp_path / "run", cfg=cfg, log=lambda m: None)
    assert summary["status"] == "OK", summary["log"][-3:]
    res = tmp_path / "run" / "vrij_as" / "resultaat"
    report = json.loads((res / "report.json").read_text(encoding="utf-8"))
    assert report["niveau"] == 3
    dims = {d["name"]: d for d in report["dimensions"]}
    truth = {"diameter": [14.0, 20.0, 30.0], "lengte": [10.0, 25.0, 40.0]}
    for name, d in dims.items():  # binnen U95, en wat gesnapt is, precies op de ontwerpmaat
        t = 75.0 if name == "totale lengte" else min(truth[name.split()[0]], key=lambda v: abs(v - d["measured"]))
        assert abs(d["measured"] - t) <= d["u95"], (name, d)
        assert not d["snapped"] or d["value"] == t, (name, d)
    assert sorted(dims[f"lengte {k}"]["value"] for k in (1, 2, 3)) == [10.0, 25.0, 40.0], dims
    assert dims["totale lengte"]["value"] == 75.0
    for name in ("model.step", "model.stl", "model.py", "scan.stl", "scan.3mf", "report.html"):
        assert (res / name).exists(), name
    assert "draaideel" in (res / "report.html").read_text(encoding="utf-8")
    ns: dict = {}
    exec(compile((res / "model.py").read_text(encoding="utf-8"), "model.py", "exec"), ns)  # noqa: S102
    volume = math.pi * (7 ** 2 * 25 + 15 ** 2 * 10 + 10 ** 2 * 40)
    assert ns["model"].val().Volume() == pytest.approx(volume, rel=1e-3)
    assert cq.importers.importStep(str(res / "model.step")).val().Volume() == pytest.approx(volume, rel=1e-3)


# ----------------------------------------------------------------------------- zonder textuur (v0.20)

UPRIGHT = turning.Turned(p=np.zeros(3), a=np.array([0.0, 0.0, 1.0]), stations=[0.0, 8.0, 30.0],
                         diameters=[30.0, 16.0], chamfers={2: (2.0, 2.0)}, source="silhouetten")


def silhouettes(model, elevations=(35.0, 55.0, 70.0), per_ring=10, dist=260.0, f=1400.0, size=(720, 560)):
    """Foto's van een draaideel op de mat (z = 0, assenstelsel van het onderdeel = dat van de mat): per ring van
    camera's rondom op een hoogte, het silhouet als masker. Het profiel (een afronding in 16 stukjes) wordt gesneden bij
    elk hol hoekpunt; elk stuk rondgedraaid is convex, zijn silhouet is de omhullende van zijn geprojecteerde
    randcirkels, en een pixel hoort bij het onderdeel als zijn midden in een van die omhullenden ligt."""
    from scipy.spatial import ConvexHull

    from camtocad.calib import Pose, project
    from camtocad.masks import ViewMasks
    e1, e2 = primitives._basis(model.a)
    th = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    ring = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    prof = np.asarray(model.profile(16))  # (v0.28) gesneden bij elk hol hoekpunt: elk stuk rondgedraaid is convex
    d = np.diff(prof, axis=0)
    turn = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]  # > 0: een hol hoekpunt
    cuts = [0] + [k for k in range(1, len(prof) - 1) if turn[k - 1] > 1e-9] + [len(prof) - 1]
    pieces = [np.concatenate([model.p + t * model.a + rr * ring for t, rr in prof[c0:c1 + 1]])
              for c0, c1 in itertools.pairwise(cuts)]
    target = model.p + 0.5 * model.length * model.a
    K = np.array([[f, 0.0, size[0] / 2], [0.0, f, size[1] / 2], [0.0, 0.0, 1.0]])
    vv, uu = np.mgrid[0:size[1], 0:size[0]]
    views = []
    for n_ring, el in enumerate(np.radians(elevations)):
        for k in range(per_ring):
            az = 2 * np.pi * (k + 0.37 * n_ring) / per_ring
            C = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            z = (target - C) / np.linalg.norm(target - C)
            x = np.cross(z, [0.0, 0.0, 1.0])
            x /= np.linalg.norm(x)
            R = np.stack([x, np.cross(z, x), z])
            pose = Pose(f"r{n_ring}_{k}", R, -R @ C)
            fg = np.zeros(size[::-1], bool)
            for P in pieces:
                uv, _ = project(P, pose, K)
                poly = uv[ConvexHull(uv).vertices]
                lo, hi = np.floor(poly.min(axis=0)).astype(int), np.ceil(poly.max(axis=0)).astype(int) + 1
                box = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
                Q = np.column_stack([uu[box].ravel(), vv[box].ravel()]).astype(float)
                fg[box] |= turning._inside_convex(Q, poly).reshape(uu[box].shape)
            views.append((pose, ViewMasks(fg=fg, bg=~fg, valid=np.ones_like(fg), edge_bg=~fg)))
    return turning.Silhouettes(views, K, np.eye(3), np.zeros(3))


@pytest.fixture(scope="module")
def upright_photos():
    return silhouettes(UPRIGHT)


def test_stations_and_an_end_chamfer_on_the_silhouettes(upright_photos):
    """Zonder stereo: de grenzen van een staand draaideel (de voet staat op de mat) en de faas bovenaan, vanuit een
    begin dat er 0,6-0,7 mm naast ligt en geen faas heeft, op de omtrek in de foto's."""
    start = turning.Turned(p=np.array([0.1, -0.1, 0.0]), a=np.array([0.0, 0.0, 1.0]), stations=[0.0, 8.7, 30.6],
                           diameters=[30.2, 15.9], source="silhouetten")
    model = turning.refine_stations(start, upright_photos, fixed_start=True)
    model = turning.refine_on_silhouettes(model, upright_photos)
    model = turning.refine_stations(model, upright_photos, window=1.0, fixed_start=True)
    assert model.stations == pytest.approx([0.0, 8.0, 30.0], abs=0.1)
    assert model.diameters == pytest.approx([30.0, 16.0], abs=0.05)
    assert model.chamfers == {2: (2.0, 2.0)} and model.p == pytest.approx([0.0, 0.0, 0.0], abs=0.05)
    assert all(model.from_plane)  # op de silhouetten (en op de mat) even precies als uit een vlak


CHAMFERED = turning.Turned(p=np.array([-37.5, 0.0, 15.0]), a=np.array([1.0, 0.0, 0.0]), stations=[0.0, 40.0, 50.0, 75.0],
                           diameters=[20.0, 30.0, 14.0], chamfers={1: (1.5, 1.5), 2: (1.5, 1.5)}, source="silhouetten")


@pytest.fixture(scope="module")
def chamfered_photos():
    return silhouettes(CHAMFERED)


def test_shoulder_chamfers_on_the_silhouettes(chamfered_photos):
    """v0.27, zonder stereo: de fazen op de kraag van een liggende as (op de hoek van de kraag, niet op de dunnere trap
    ernaast), vanuit grenzen die er 0,5 mm naast liggen en zonder fazen, op de omtrek in de foto's."""
    truth, sil = CHAMFERED, chamfered_photos
    start = turning.Turned(p=truth.p, a=truth.a, stations=[0.0, 40.5, 49.5, 75.0], diameters=truth.diameters,
                           source="silhouetten")
    model = turning.refine_stations(start, sil)
    model = turning.refine_on_silhouettes(model, sil, free_direction=True)
    model = turning.refine_stations(model, sil, window=1.0)
    assert model.stations == pytest.approx([0.0, 40.0, 50.0, 75.0], abs=0.1)
    assert model.chamfers == {1: (1.5, 1.5), 2: (1.5, 1.5)}


def test_corners_on_the_silhouettes(chamfered_photos):
    """v0.28: de mesh rondt elke hoek wat af, waardoor een afronding of een faas te groot uitvalt. Op de silhouetten
    (exacte maskers): de ronde kraagrand en de holle afronding (R2) vanuit 2,25 en 2,35 terug op 2, en de fazen
    (1,5 onder 45°) van een andere as vanuit 1,7 terug op 1,5."""
    lying = {"p": np.array([-37.5, 0.0, 15.0]), "a": np.array([1.0, 0.0, 0.0]), "stations": [0.0, 25.0, 35.0, 75.0],
             "diameters": [14.0, 30.0, 20.0]}
    round_sil = silhouettes(turning.Turned(**lying, rounds={1: 2.0}, fillets={2: 2.0}))
    model = turning.refine_corners(turning.Turned(**lying, rounds={1: 2.25}, fillets={2: 2.35}), round_sil)
    assert model.rounds == {1: pytest.approx(2.0, abs=0.05)} and model.fillets == {2: pytest.approx(2.0, abs=0.05)}
    assert not model.chamfers
    model = turning.refine_corners(replace(CHAMFERED, chamfers={1: (1.7, 1.7), 2: (1.7, 1.7)}), chamfered_photos)
    assert not model.rounds and sorted(model.chamfers) == [1, 2]
    assert all(c == pytest.approx((1.5, 1.5), abs=0.05) for c in model.chamfers.values()), model.chamfers


def test_the_simplest_profile():
    """Buren met dezelfde diameter worden één trap; een trap met een diameter tussen die van zijn buren is (kort, of
    desgevraagd altijd) opvulling van een binnenhoek en gaat op in de kleinste buur."""
    def model(stations, diameters):
        return turning.Turned(p=np.zeros(3), a=np.array([0.0, 0.0, 1.0]), stations=stations, diameters=diameters)

    m = turning.simplify(model([0.0, 8.9, 16.5, 30.4], [30.0, 19.4, 16.0]))
    assert m.stations == [0.0, 8.9, 16.5, 30.4]  # 7,6 mm: te lang voor opvulling
    m = turning.simplify(model([0.0, 8.9, 16.5, 30.4], [30.0, 19.4, 16.0]), max_fill_mm=math.inf)
    assert m.stations == [0.0, 8.9, 30.4] and m.diameters == [30.0, 16.0]
    m = turning.simplify(model([0.0, 3.0, 20.0], [16.0, 30.0]))  # een smalle trap onder een brede: niets
    assert m.diameters == [16.0, 30.0]
    m = turning.simplify(model([0.0, 10.0, 12.0, 40.0], [14.0, 22.0, 30.0]))  # opvulling naast een smallere trap
    assert m.stations == [0.0, 12.0, 40.0] and m.diameters == [14.0, 30.0]
    m = turning.simplify(model([0.0, 10.0, 20.0], [20.0, 20.3]))
    assert m.stations == [0.0, 20.0] and m.diameters == pytest.approx([20.15])


def test_a_profile_from_the_silhouettes_alone(upright_photos):
    """Van begin tot eind zonder stereo: de mesh is de omhullende van de silhouetten, die de binnenhoek boven de voet
    opvult (een kegel tot 7 mm boven de voet). De kandidaten: liggend valt af (de mesh ligt niet om die as), staand
    eerst het profiel zonder de opvulling: voet en pen met de faas."""
    def hull(P):
        radial = np.linalg.norm(P[..., :2], axis=-1)
        pin = np.minimum(cylinder(P, (0, 0, 0), (0, 0, 1), 8.0, 0, 30), (36.0 - radial - P[..., 2]) / math.sqrt(2))
        fill = np.minimum(cylinder(P, (0, 0, 0), (0, 0, 1), 15.0, 0, 15), (15.0 - radial) - (P[..., 2] - 8.0))
        return np.maximum.reduce([cylinder(P, (0, 0, 0), (0, 0, 1), 15.0, 0, 8), pin, fill])

    mesh = sdf_mesh(hull, (-18, -18, -3), (18, 18, 33))
    candidates, _ = turning.from_silhouettes(mesh, upright_photos)
    assert candidates and all(c.orientation() == "staand (as langs Z)" for c in candidates)
    assert all(c.explained > 0.95 for c in candidates)  # de omtrek ligt op de rand in de foto's
    first = candidates[0]
    assert first.diameters == pytest.approx([30.0, 16.0], abs=0.05)
    assert first.stations == pytest.approx([0.0, 8.0, 30.0], abs=0.1)
    assert first.chamfers == {2: (2.0, 2.0)} and first.source == "silhouetten"



def test_a_cross_hole_where_the_photos_see_through():
    """v0.25: een liggende as (Ø 20 x 40, kraag Ø 30 x 10, Ø 14 x 25) met een dwarsgat Ø 5 rechtop door de Ø 20-trap,
    20 mm van de begin-kant, dat de vrije vorm niet herkende. Van bijna recht boven zien de foto's (exacte maskers)
    erdoor de mat: daar komt het gat, door de as, met de diameter en de plaats op de silhouetten."""
    pytest.importorskip("cadquery")
    from camtocad import stresstest
    views, K = exact_views(stresstest.shaft_cross_hole(), target=(0, 0, 15), elevations=(40.0, 80.0, 88.0))
    model = turning.Turned(p=np.array([-37.5, 0.0, 15.0]), a=np.array([1.0, 0, 0]), stations=[0.0, 40.0, 50.0, 75.0],
                           diameters=[20.0, 30.0, 14.0], from_plane=[True] * 4)
    sil = turning.Silhouettes(views, K, np.eye(3), np.zeros(3))
    out = turning.add_cross_holes(model, [], views, K, np.eye(3), np.zeros(3), sil)
    (hole,) = out.cross_holes
    assert abs(hole.a @ [0, 0, 1]) == pytest.approx(1.0) and hole.precise and out.notes
    assert hole.diameter == pytest.approx(5.0, abs=0.15)
    assert (hole.p - model.p) @ model.a == pytest.approx(20.0, abs=0.2) and hole.p[1:] == pytest.approx([0, 15])
    snapped, snaps = turning.measure(out, h=0.5)
    dims = {d["name"]: d for d in turning.dimensions(snapped, snaps)}
    assert dims["dwarsgat 1 Ø"]["value"] == 5.0 and dims["dwarsgat 1 plaats"]["value"] == 20.0
    truth = math.pi * (100 * 40 + 225 * 10 + 49 * 25)
    assert turning.build(snapped).val().Volume() == pytest.approx(truth - math.pi * 6.25 * 20, rel=2e-3)
    text = turning.script(snapped, snaps)
    ns: dict = {}
    exec(compile(text, "model.py", "exec"), ns)  # noqa: S102
    assert ns["model"].val().Volume() == pytest.approx(turning.build(snapped).val().Volume(), rel=1e-6)
    # herkende de vrije vorm de boring wel (iets ernaast: Ø 4,8, 1° scheef, 0,3 mm van de as), dan wordt die het gat
    bore = primitives.Shape(kind="cilinder", idx=np.arange(3), area=300.0, rms=0.05, p=np.array([-17.2, 0.3, 15.0]),
                            a=np.array([0.02, 0, 1]) / math.hypot(0.02, 1), r=2.4, hole=True, coverage_deg=360.0,
                            name="boring 1")
    model.unexplained = ["boring 1"]
    out = turning.add_cross_holes(model, [bore], views, K, np.eye(3), np.zeros(3), sil)
    (hole,) = out.cross_holes
    assert hole.a == pytest.approx([0, 0, 1]) and hole.precise and not out.notes
    assert out.used == ["boring 1"] and out.unexplained == []
    assert hole.diameter == pytest.approx(5.0, abs=0.15) and (hole.p - model.p) @ model.a == pytest.approx(20, abs=0.2)


@pytest.mark.slow
@pytest.mark.stress
def test_a_turned_part_without_texture_from_photos(tmp_path):
    """Van begin tot eind zonder textuur (geen stereo): het staande draaideel (32 foto's) wordt een draaideel,
    rechtstreeks op de silhouetten gefit. Elke maat binnen zijn U95; de diameters en de schouder gesnapt op de
    ontwerpmaat. De faas bovenaan en de hoogte ruilen op de silhouetten tegen elkaar af (§3v): die binnen hun ruimere
    U95, en wat gesnapt is, goed."""
    from camtocad import stresstest
    cfg = dict(stresstest.SCENARIOS["draai_glad_staand"], rings=((35.0, 12), (55.0, 10), (72.0, 6)), top_views=4)
    summary = stresstest.run("draai_glad_staand", tmp_path / "run", cfg=cfg, log=lambda m: None)
    assert summary["status"] == "OK", summary["log"][-3:]
    res = tmp_path / "run" / "draai_glad_staand" / "resultaat"
    report = json.loads((res / "report.json").read_text(encoding="utf-8"))
    assert report["niveau"] == 3 and report["draaideel"]["bron"] == "silhouetten"
    dims = {d["name"]: d for d in report["dimensions"]}
    truth = {"diameter 1": 30.0, "diameter 2": 16.0, "lengte 1": 8.0, "lengte 2": 22.0, "totale lengte": 30.0,
             "faas eind": 2.0}
    assert set(dims) == set(truth), dims
    for name, t in truth.items():
        assert abs(dims[name]["measured"] - t) <= dims[name]["u95"], (name, dims[name])
        assert not dims[name]["snapped"] or dims[name]["value"] == t, (name, dims[name])
    for name in ("diameter 1", "diameter 2", "lengte 1"):
        assert dims[name]["value"] == truth[name], (name, dims[name])
