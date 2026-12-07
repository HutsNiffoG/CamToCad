"""Draaidelen (v0.19, V18): een onderdeel dat om een as gedraaid is, uit de vrije vorm als parametrisch model."""

import json
import math

import numpy as np
import pytest
from sdfmesh import box, cylinder, sdf_mesh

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
    assert all(model.from_plane) and not model.chamfers and model.bore == 0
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
