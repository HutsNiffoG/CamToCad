"""Extrusiedelen (v0.21, V20 niveau 2): een profiel uitgetrokken langs een as, met doorgaande gaten."""

import math

import numpy as np
import pytest
from sdfmesh import box, cylinder, sdf_mesh

from camtocad import extrusion, primitives


def l_bracket(P):
    """Op de plaat: plaat 60 x 40 x 6, flens 6 dik en 40 hoog aan de rechterkant (x 54..60), gat Ø 8 door de plaat op
    (20, 20). Het profiel (een L) ligt in het XZ-vlak, uitgetrokken langs Y over 40 mm."""
    body = np.maximum(box(P, (0, 0, 0), (60, 40, 6)), box(P, (54, 0, 0), (60, 40, 40)))
    return np.minimum(body, -cylinder(P, (20, 20, -5), (0, 0, 1), 4.0, 0, 20))


def detect(fn, lo, hi):
    mesh = sdf_mesh(fn, lo, hi)
    stereo = mesh.V[:, 2] > 0.01  # de onderkant ziet geen foto
    shapes = primitives.detect(mesh, stereo=stereo)
    return mesh, shapes, *extrusion.detect(mesh, shapes, stereo=stereo)


@pytest.fixture(scope="module")
def bracket():
    return detect(l_bracket, (-3, -3, -3), (63, 43, 43))


def test_an_l_bracket(bracket):
    """Langs Y uitgetrokken; het profiel is de L, met de lijnen op de ware plaats vanaf de randen; het gat door de
    plaat; gesnapt alles precies op de ontwerpmaat."""
    _, _, model, why = bracket
    assert model is not None, why
    assert model.orientation() == "uitgetrokken langs Y" and model.length == pytest.approx(40.0, abs=0.15)
    assert model.u @ [1, 0, 0] == pytest.approx(1.0) and model.v @ [0, 0, 1] == pytest.approx(1.0)
    P = np.array(model.vertices())
    assert sorted(map(tuple, np.round(P, 0))) == sorted([(0, 0), (60, 0), (60, 40), (54, 40), (54, 6), (0, 6)])
    assert np.abs(P - np.round(P)).max() < 0.15 and all(model.from_plane)
    (hole,) = model.holes
    assert hole.diameter == pytest.approx(8.0, abs=0.35) and abs(hole.a @ [0, 0, 1]) == pytest.approx(1.0)
    assert hole.t1 - hole.t0 == pytest.approx(6.0, abs=0.15)
    assert model.explained > 0.95 and not model.unexplained
    snapped, snaps = extrusion.measure(model, h=0.5)
    dims = {d["name"]: d for d in extrusion.dimensions(snapped, snaps)}
    assert {n: dims[n]["value"] for n in ("x 1", "x 2", "z 1", "z 2", "lengte", "gat 1 x", "gat 1 y")} == {
        "x 1": 54.0, "x 2": 60.0, "z 1": 6.0, "z 2": 40.0, "lengte": 40.0, "gat 1 x": 20.0, "gat 1 y": 20.0}
    assert all(dims[n]["snapped"] for n in dims if n != "gat 1 Ø")  # de diameter uit de mesh is onzeker


def test_the_solid_and_the_script_agree(bracket):
    """Het solid heeft het volume van de ware beugel; het gegenereerde script levert hetzelfde model."""
    pytest.importorskip("cadquery")
    _, _, model, _ = bracket
    snapped, snaps = extrusion.measure(model, h=0.5)
    snapped.holes[0].diameter = 8.0
    truth = 60 * 40 * 6 + 6 * 40 * 34 - math.pi * 16 * 6
    solid = extrusion.build(snapped)
    assert solid.val().Volume() == pytest.approx(truth, rel=1e-3)
    text = extrusion.script(snapped, snaps, {"scan": "beugel"})
    ns: dict = {}
    exec(compile(text, "model.py", "exec"), ns)  # noqa: S102 - ons eigen, net gegenereerde script
    assert ns["model"].val().Volume() == pytest.approx(solid.val().Volume(), rel=1e-6)
    assert "x1 = 54.0" in text and "lengte = 40.0" in text and "gat1_x = 20.0" in text
    assert extrusion.surface_mesh(snapped).volume() == pytest.approx(truth, rel=0.01)


def test_parts_that_are_not_extruded():
    """Een blok met een verhoging op een hoek (langs elke richting een vlak halverwege; met een verhoging over de hele
    breedte is het wel een extrusiedeel, met een L als profiel), en een liggende as (cilinders, geen vlakken)."""
    _, _, model, why = detect(lambda P: np.maximum(box(P, (0, 0, 0), (60, 30, 10)), box(P, (0, 0, 0), (25, 15, 20))),
                              (-3, -3, -3), (63, 33, 23))
    assert model is None and "halverwege" in why, why
    _, _, model, why = detect(lambda P: cylinder(P, (0, 15, 10), (1, 0, 0), 10.0, 5, 55), (2, 2, -3), (58, 28, 23))
    assert model is None, why


def test_the_profile_from_lines():
    """De hoekpunten zijn de snijpunten van de lijnen van opeenvolgende zijden, ook met een schuine zijde (een
    rechthoek 30 x 20 met een faas van 5 mm op de hoek rechtsboven)."""
    lijnen = [(270.0, 0.0), (0.0, 30.0), (45.0, 45 / math.sqrt(2)), (90.0, 20.0), (180.0, 0.0)]
    P = extrusion.profiel_uit_lijnen(lijnen, [0, 1, 2, 3, 4])
    assert np.allclose(P, [(0, 0), (30, 0), (30, 15), (25, 20), (0, 20)], atol=1e-9)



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


def test_a_missed_hole_is_added():
    """v0.22: de L-beugel met ook een gat Ø 10 door de flens (as langs X op y 20, z 26), dat de vrije vorm niet
    herkende. In de foto's (exacte maskers van de echte beugel) is door het model zonder dat gat heen de mat te zien;
    daar komt het gat, met de diameter en de plaats op de silhouetten."""
    cq = pytest.importorskip("cadquery")
    from camtocad import turning
    flange_hole = cq.Workplane("YZ").center(20, 26).circle(5).extrude(6)
    true = (cq.Workplane("XY").box(60, 40, 6, centered=False).union(cq.Workplane("XY").box(6, 40, 40, centered=False))
            .cut(cq.Workplane("XY").center(40, 20).circle(4).extrude(6)).cut(flange_hole))
    views, K = exact_views(true)
    lines = [(270.0, 0.0), (0.0, 60.0), (90.0, 6.0), (0.0, 6.0), (90.0, 40.0), (180.0, 0.0)]
    model = extrusion.Extruded(o=np.zeros(3), u=np.array([1.0, 0, 0]), v=np.array([0, 0, 1.0]), d=np.array([0, 1.0, 0]),
                               length=40.0, lines=lines, edges=[0, 1, 2, 3, 4, 5],
                               holes=[extrusion.Hole(p=np.array([40.0, 20, 0]), a=np.array([0, 0, 1.0]), t0=0.0,
                                                     t1=6.0, diameter=8.0, name="boring 1")])
    sil = turning.Silhouettes(views, K, np.eye(3), np.zeros(3))
    out = extrusion.add_missed_hole(model, views, K, np.eye(3), np.zeros(3), sil)
    assert len(out.holes) == 2 and out.notes
    hole = out.holes[1]
    assert abs(hole.a @ [1, 0, 0]) == pytest.approx(1.0) and hole.t1 - hole.t0 == pytest.approx(6.0, abs=0.01)
    assert hole.diameter == pytest.approx(10.0, abs=0.15) and hole.precise
    assert hole.p[1:] == pytest.approx([20.0, 26.0], abs=0.2)
    assert extrusion.add_missed_hole(out, views, K, np.eye(3), np.zeros(3), sil).holes == out.holes  # niets meer


def bent_sheet(P):
    """Gebogen plaat (v0.23): 3 mm dik en 30 breed (langs Y), liggend been tot x = 40, staand been tot z = 30 aan de
    linkerkant, de bocht om (6, 6) met binnenstraal 3 en buitenstraal 6."""
    rho = np.hypot(P[..., 0] - 6.0, P[..., 2] - 6.0)
    # de bocht loopt een halve mm door in de rechte stukken (anders blijft er op de naad een wand binnenin staan)
    bend = np.minimum.reduce([6.0 - rho, rho - 3.0, 6.5 - P[..., 0], 6.5 - P[..., 2], P[..., 1], 30.0 - P[..., 1]])
    return np.maximum.reduce([box(P, (6, 0, 0), (40, 30, 3)), box(P, (0, 0, 6), (3, 30, 30)), bend])


def test_a_bent_sheet():
    """Een L van gebogen plaat: het scherpe profiel uit de vlakken, met de binnenbocht (hol, R 3) en de buitenbocht
    (bol, R 6) als afrondingen van de twee hoeken; de cel van de scherpe buitenhoek hoort bij het profiel, ook al ligt
    hij grotendeels buiten de plaat. Het solid en het script hebben het volume van de echte plaat."""
    pytest.importorskip("cadquery")
    _, _, model, why = detect(bent_sheet, (-3, -3, -3), (43, 33, 33))
    assert model is not None, why
    P = np.array(model.vertices())
    assert sorted(map(tuple, np.round(P, 0))) == sorted([(0, 0), (40, 0), (40, 3), (3, 3), (3, 30), (0, 30)])
    radii = {tuple(np.round(P[i], 0)): r for i, r in model.radii.items()}
    assert radii.keys() == {(0.0, 0.0), (3.0, 3.0)}, model.radii
    assert radii[(0.0, 0.0)] == pytest.approx(6.0, abs=0.35) and radii[(3.0, 3.0)] == pytest.approx(3.0, abs=0.35)
    assert model.explained > 0.95
    snapped, snaps = extrusion.measure(model, h=0.5)
    snapped.radii = {i: round(r) for i, r in snapped.radii.items()}
    truth = 30 * (34 * 3 + 24 * 3 + math.pi / 4 * (36 - 9))
    assert extrusion.build(snapped).val().Volume() == pytest.approx(truth, rel=2e-3)
    text = extrusion.script(snapped, snaps)
    ns: dict = {}
    exec(compile(text, "model.py", "exec"), ns)  # noqa: S102
    assert ns["model"].val().Volume() == pytest.approx(extrusion.build(snapped).val().Volume(), rel=1e-6)
    assert "stralen = {" in text and "R1 = " in text


def test_the_bend_outside_from_the_photos():
    """De buitenbocht van gebogen plaat zien de stereo en de vormherkenning vaak niet (hij kijkt naar de mat). Om het
    midden van de binnenbocht komt hij erbij als de foto's hem zien (exacte maskers van de plaat); bij een gefreesde L
    met alleen een afgeronde binnenhoek blijft de buitenhoek scherp."""
    cq = pytest.importorskip("cadquery")
    from camtocad import stresstest
    sheet = stresstest.sheet_bracket().translate((20, 15, 0))
    views, K = exact_views(sheet, target=(20, 15, 10))
    lines = [(270.0, 0.0), (0.0, 40.0), (90.0, 3.0), (180.0, -3.0), (90.0, 30.0), (180.0, 0.0)]
    edges = [0, 1, 2, 3, 4, 5]
    model = extrusion.Extruded(o=np.zeros(3), u=np.array([1.0, 0, 0]), v=np.array([0, 0, 1.0]), d=np.array([0, 1.0, 0]),
                               length=30.0, lines=lines, edges=edges, radii={3: 3.0})
    out = extrusion.add_bend_radii(model, views, K, np.eye(3), np.zeros(3))
    assert out.radii.keys() == {0, 3} and out.radii[0] == pytest.approx(6.0, abs=0.01) and out.notes
    plane = cq.Plane(origin=(0, 0, 0), xDir=(1, 0, 0), normal=(0, -1, 0))
    milled = (cq.Workplane(plane).moveTo(0, 0).lineTo(40, 0).lineTo(40, 3).lineTo(6, 3)
              .threePointArc((6 - 3 / 2 ** 0.5, 6 - 3 / 2 ** 0.5), (3, 6)).lineTo(3, 30).lineTo(0, 30).close()
              .extrude(-30))
    views, K = exact_views(milled, target=(20, 15, 10))
    assert extrusion.add_bend_radii(model, views, K, np.eye(3), np.zeros(3)).radii == {3: 3.0}


def test_the_profile_on_the_silhouettes():
    """v0.24: de zijden zonder vlak en de stralen op de silhouetten (exacte maskers van de gebogen plaat). Het begin
    zoals uit de mesh: de kopse kant van het liggende been 0,3 mm te ver (er is daar geen betrouwbaar vlak), de
    binnenbocht 0,25 mm te klein; de buitenbocht volgt de binnenbocht (om hetzelfde midden)."""
    pytest.importorskip("cadquery")
    from camtocad import stresstest, turning
    views, K = exact_views(stresstest.sheet_bracket().translate((20, 15, 0)), target=(20, 15, 10))
    lines = [(270.0, 0.0), (0.0, 40.0), (90.0, 3.0), (180.0, -3.0), (90.0, 30.0), (180.0, 0.3)]
    model = extrusion.Extruded(o=np.zeros(3), u=np.array([1.0, 0, 0]), v=np.array([0, 0, 1.0]), d=np.array([0, 1.0, 0]),
                               length=30.0, lines=lines, edges=[0, 1, 2, 3, 4, 5], radii={0: 5.75, 3: 2.75},
                               bends={0: 3}, from_plane=[True, True, True, True, True, False])
    sil = turning.Silhouettes(views, K, np.eye(3), np.zeros(3))
    out = extrusion.refine_profile(model, views, K, np.eye(3), np.zeros(3), sil)
    P = np.array(out.vertices()) + [out.o[0], out.o[2]]
    assert P[:, 0].min() == pytest.approx(0.0, abs=0.05) and all(out.from_plane) and out.radii_precise
    assert out.radii[3] == pytest.approx(3.0, abs=0.1) and out.radii[0] == pytest.approx(6.0, abs=0.1)
    snapped, snaps = extrusion.measure(out, h=0.5)
    dims = {d["name"]: d for d in extrusion.dimensions(snapped, snaps)}
    assert {n: d["value"] for n, d in dims.items() if n.startswith("R ")} == {"R 1": 6.0, "R 2": 3.0}

@pytest.mark.slow
@pytest.mark.stress
def test_an_extruded_part_from_photos(tmp_path):
    """Van begin tot eind: de L-beugel met textuur (32 foto's), tot v0.20 een vrije vorm, wordt een extrusiedeel. Elke
    maat binnen zijn U95, wat gesnapt is precies op de ontwerpmaat; het gat in de plaat op de silhouetten (Ø 8);
    model.step, model.py, de scan als mesh en de vlakken in referentie.step zijn er, en het script levert hetzelfde
    solid. (Dit is ook de test van begin tot eind van de vrije vorm met textuur.)"""
    import json

    from camtocad import stresstest
    cq = pytest.importorskip("cadquery")
    cfg = dict(stresstest.SCENARIOS["vrij_beugel"], rings=((35.0, 12), (55.0, 10), (72.0, 6)), top_views=4)
    summary = stresstest.run("vrij_beugel", tmp_path / "run", cfg=cfg, log=lambda m: None)
    assert summary["status"] == "OK", summary["log"][-3:]
    res = tmp_path / "run" / "vrij_beugel" / "resultaat"
    report = json.loads((res / "report.json").read_text(encoding="utf-8"))
    assert report["niveau"] == 3 and report["extrusiedeel"]["orientatie"] == "uitgetrokken langs Y"
    dims = {d["name"]: d for d in report["dimensions"]}
    truth = stresstest.OBJECTS["beugel3d"][1]
    for name, d in dims.items():
        t = stresstest.truth_of(name, d["measured"], truth)
        assert t is not None and abs(d["measured"] - t) <= d["u95"], (name, d)
        assert not d["snapped"] or d["value"] == t, (name, d)
    assert dims["gat 1 Ø"]["value"] == 8.0 and report["extrusiedeel"]["gaten"][0]["op_silhouetten"]
    assert {dims[n]["value"] for n in ("z 1", "z 2")} == {6.0, 40.0} and dims["lengte"]["value"] == 40.0
    for name in ("model.step", "model.stl", "model.py", "scan.stl", "scan.3mf", "referentie.step", "report.html"):
        assert (res / name).exists(), name
    assert "extrusiedeel" in (res / "report.html").read_text(encoding="utf-8")
    ns: dict = {}
    exec(compile((res / "model.py").read_text(encoding="utf-8"), "model.py", "exec"), ns)  # noqa: S102
    step = cq.importers.importStep(str(res / "model.step")).val().Volume()
    assert ns["model"].val().Volume() == pytest.approx(step, rel=1e-6)
