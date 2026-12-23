"""Opdrachtregel: `camtocad mat | controleer | scan | valideer | demo | server | opruimen | doctor | stresstest`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .mat import PRESETS, PRINTABLE

MATS = ["AUTO"] + list(PRESETS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="camtocad",
                                     description="Cam-to-CAD route A: lokaal en open source van foto's naar CAD.")
    parser.add_argument("--version", action="version", version=f"camtocad {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("mat", help="printbare kalibratiemat maken (PDF, PNG-voorbeeld, JSON)")
    p.add_argument("--formaat", type=str.upper, choices=[n.upper() for n in PRINTABLE], default="A4",
                   help="A4, A3 of Letter")
    p.add_argument("--uit", default=".", help="uitvoermap (standaard: huidige map)")

    p = sub.add_parser("scan", help="map met foto's van een onderdeel op de mat verwerken")
    p.add_argument("fotos", help="map met foto's (JPG/PNG)")
    p.add_argument("--uit", help="uitvoermap (standaard: <fotos>_cad)")
    p.add_argument("--mat", type=str.upper, choices=MATS, default="AUTO",
                   help="kalibratiemat; standaard herkend aan de markers in de foto's")
    p.add_argument("--max-zijde", type=int, default=2000, help="werkresolutie, langste zijde in pixels")
    p.add_argument("--snapdrempel", type=float, default=0.8, help="minimale kans om een maat te snappen (0-1)")
    p.add_argument("--inch", action="store_true", help="snappen naar inchmaten in plaats van mm")
    p.add_argument("--meetlijn", type=float, nargs="+", metavar="MM", default=None,
                   help="gemeten lengte (mm) van de 100 mm-meetlijnen op de geprinte mat: X (onder) en eventueel "
                        "Y (links); één waarde geldt voor beide. Corrigeert de printschaal en verkleint de U95 "
                        "(zonder meting telt 0,3%% printschaal mee)")
    p.add_argument("--vorm", choices=("auto", "plat", "vrij"), default="auto",
                   help="auto: een plat onderdeel als parametrisch model, en is het niet plat, de vorm als mesh; "
                        "plat: alleen het parametrische model; vrij: meteen de vorm als mesh (STL, 3MF), voor een "
                        "onderdeel dat niet plat is")

    p = sub.add_parser("controleer", help="fotoset snel controleren vóór het verwerken (mat, scherpte, dekking)")
    p.add_argument("fotos", help="map met foto's (JPG/PNG)")
    p.add_argument("--mat", type=str.upper, choices=MATS, default="AUTO")

    p = sub.add_parser("valideer", help="scans van echte onderdelen vergelijken met schuifmaatmetingen (maten.json)")
    p.add_argument("map", help="map met per onderdeel een submap met foto's en maten.json (of één zo'n map)")
    p.add_argument("--opnieuw", action="store_true",
                   help="alle scans opnieuw verwerken, ook als er al een resultaat is")
    p.add_argument("--eis-dekking", type=float, default=None, metavar="FRACTIE",
                   help="foutcode als minder dan deze fractie van de fouten binnen U95 valt (bijv. 0.9)")

    p = sub.add_parser("demo", help="synthetische testscan renderen en verwerken (zonder camera)")
    p.add_argument("--uit", default="camtocad-demo")

    p = sub.add_parser("server", help="lokale webserver: foto's uploaden vanaf je telefoon via wifi (met --lan)")
    p.add_argument("--lan", action="store_true",
                   help="bereikbaar op het lokale netwerk (wifi), voor je telefoon; zonder: alleen op deze pc")
    p.add_argument("--host", default=None, help="adres om op te luisteren (standaard 127.0.0.1, met --lan 0.0.0.0)")
    p.add_argument("--poort", type=int, default=8000)
    p.add_argument("--data", default=str(Path.home() / "camtocad-data"))
    p.add_argument("--token", default=None, help="toegangscode (standaard: willekeurig gegenereerd)")
    p.add_argument("--https-poort", type=int, default=8443,
                   help="poort voor https, nodig voor de camera op de telefoon (live begeleiding); 0: geen https")
    p.add_argument("--max-gb", type=float, default=None, metavar="GB",
                   help="grens voor de datamap: daarboven weigert de server nieuwe foto's")
    p.add_argument("--bewaar-fotos", type=float, default=None, metavar="DAGEN",
                   help="foto's van scans die zo lang klaar zijn opruimen (model, rapport en metingen blijven)")

    p = sub.add_parser("opruimen", help="foto's van oude, verwerkte scans in de datamap weghalen")
    p.add_argument("--data", default=str(Path.home() / "camtocad-data"))
    p.add_argument("--ouder-dan", type=float, required=True, metavar="DAGEN",
                   help="scans die minstens zo lang klaar (of mislukt) zijn")
    p.add_argument("--proef", action="store_true", help="alleen tonen wat er weg zou gaan")

    p = sub.add_parser("doctor", help="de installatie controleren (pakketten, OpenCV, CadQuery, geheugen, schijf)")
    p.add_argument("--data", default=str(Path.home() / "camtocad-data"),
                   help="map om te controleren op schrijfbaarheid en vrije ruimte (standaard: de datamap van de server)")
    p.add_argument("--snel", action="store_true", help="zonder de trage controles (matdetectie en CadQuery)")

    p = sub.add_parser("stresstest", help="synthetische stresstests draaien en met de waarheid vergelijken "
                                          "(voor ontwikkelaars, zie docs/STRESSTEST.md)")
    p.add_argument("scenarios", nargs="*", help="scenario's: naam of naam:zaad (standaard alle, zie --lijst)")
    p.add_argument("--uit", default="stresstest", help="uitvoermap (standaard: stresstest)")
    p.add_argument("--cache", default=None, help="map om gerenderde scans te bewaren en te hergebruiken")
    p.add_argument("--grijs", action="store_true", help="kleurscans als grijsbeelden verwerken (controle)")
    p.add_argument("--parallel", type=int, default=1, metavar="N",
                   help="N scenario's tegelijk, elk in een eigen proces (~4-5 GB geheugen per scenario)")
    p.add_argument("--vergelijk", nargs=2, metavar=("OUD", "NIEUW"),
                   help="twee uitvoermappen naast elkaar zetten en met de waarheid vergelijken")
    p.add_argument("--lijst", action="store_true", help="de scenario's tonen")

    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows-console (cp1252) kent o.a. '≤' niet
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    try:
        if args.cmd == "mat":
            from .mat import write_mat
            paths = write_mat(args.formaat, args.uit)
            print(f"Kalibratiemat {PRESETS[args.formaat].name} geschreven:")
            for kind, path in paths.items():
                print(f"  {kind}: {path}")
            print("Print de PDF op 100% (werkelijke grootte) en meet beide 100 mm-lijnen (X en Y) na.")
        elif args.cmd == "scan":
            from .pipeline import ScanOptions, run_scan
            out = args.uit or f"{Path(args.fotos).resolve()}_cad"
            opts = ScanOptions(mat=args.mat, max_side=args.max_zijde, snap_threshold=args.snapdrempel,
                               imperial=args.inch, mat_scale=_ruler_scale(args.meetlijn), shape=args.vorm)
            result = run_scan(args.fotos, out, opts)
            _print_result(result)
        elif args.cmd == "controleer":
            from .preflight import check_folder, report_lines, summarize
            checks = check_folder(args.fotos, args.mat)
            if not checks:
                raise ValueError(f"Geen foto's (JPG/PNG) gevonden in {args.fotos}")
            print("\n".join(report_lines(checks, summarize(checks))))
        elif args.cmd == "valideer":
            from .validate import report_lines, validate, write_report
            results, summary = validate(args.map, rerun=args.opnieuw)
            root = Path(args.map)
            paths = write_report(results, summary, root if root.is_dir() else root.parent)
            print("\n".join(report_lines(results, summary)))
            print(f"\nRapport: {paths['html']}")
            if args.eis_dekking is not None and (summary["binnen_u95"] or 0.0) < args.eis_dekking:
                print(f"Dekking onder de eis van {100 * args.eis_dekking:.0f}%", file=sys.stderr)
                return 1
        elif args.cmd == "demo":
            from .pipeline import run_demo
            result = run_demo(args.uit)
            _print_result(result)
            print("Werkelijke maten: 80 x 40 x 12 mm, R3, 2 x Ø 6,6 op (10, 20) en (70, 20).")
            print(f"Vergelijken met de werkelijke maten: camtocad valideer {args.uit}")
        elif args.cmd == "server":
            from .server.app import serve
            host = args.host or ("0.0.0.0" if args.lan else "127.0.0.1")
            serve(host, args.poort, Path(args.data), args.token, args.https_poort or None, max_gb=args.max_gb,
                  keep_days=args.bewaar_fotos)
        elif args.cmd == "opruimen":
            from .server.app import JobStore
            done = JobStore(Path(args.data)).cleanup(args.ouder_dan, dry_run=args.proef)
            total = sum(b for _, b in done) / 1024 ** 3
            for job_id, b in done:
                print(f"  {job_id}: {b / 1024 ** 2:.0f} MB foto's")
            verb = "zou vrijkomen" if args.proef else "vrijgekomen"
            print(f"{len(done)} scan(s), {total:.2f} GB {verb}" if done else "Niets op te ruimen.")
        elif args.cmd == "doctor":
            from .doctor import FOUT, report_lines, run_checks
            checks = run_checks(Path(args.data), quick=args.snel)
            print("\n".join(report_lines(checks)))
            return 1 if any(c.status == FOUT for c in checks) else 0
        elif args.cmd == "stresstest":
            from . import stresstest
            if args.lijst:
                for name in stresstest.SCENARIOS:
                    print(f"  {name:20s} {stresstest.describe(name)}")
            elif args.vergelijk:
                stresstest.compare(*args.vergelijk)
            else:
                results = stresstest.run_many(args.scenarios or list(stresstest.SCENARIOS), args.uit, args.cache,
                                              args.grijs, parallel=args.parallel)
                print("\nSamenvatting:")
                for r in sorted(results, key=lambda r: r["scenario"]):
                    print(f"  {r['scenario']:20s} {r['status'][:90]}  ({r['time']} s)")
                print(f"\nVergelijken met een eerdere run: camtocad stresstest --vergelijk <oud> {args.uit}")
                if any(r["status"] != "OK" for r in results):
                    return 1
    except ValueError as e:  # ScanError en andere invoerfouten: nette melding, geen traceback
        print(f"Fout: {e}", file=sys.stderr)
        return 1
    return 0


def app_main() -> int:
    """Startpunt van de installer (V23, v0.15; PyApp). Met argumenten gewoon `camtocad`. Zonder argumenten (het
    programma is dubbelgeklikt) de webserver op het lokale netwerk, zodat je meteen met je telefoon kunt
    fotograferen; stopt hij met een fout, dan blijft het venster open tot Enter."""
    if sys.argv[1:]:
        return main(sys.argv[1:])
    print("Cam-to-CAD: de webserver start. Open de link hieronder op je telefoon (zelfde wifi), of scan de QR-code.")
    print("Andere opdrachten: start dit programma in een opdrachtvenster met de opdracht erachter, bijvoorbeeld "
          "'doctor' (de installatie controleren) of '--help'.\n")
    try:
        code = main(["server", "--lan"])
    except Exception as e:  # noqa: BLE001 - het venster mag niet stil verdwijnen
        print(f"Fout: {e}", file=sys.stderr)
        code = 1
    if code:
        try:
            input("\nDruk op Enter om te sluiten...")
        except EOFError:
            pass
    return code


def _ruler_scale(values: list[float] | None) -> tuple[float, float] | None:
    if values is None:
        return None  # niet gemeten
    if len(values) > 2:
        raise ValueError("--meetlijn: geef één waarde (X en Y gelijk) of twee (X en Y)")
    x = values[0]
    y = values[1] if len(values) > 1 else x
    return x / 100.0, y / 100.0


def _print_result(result: dict) -> None:
    if result.get("niveau") == 0:  # vrije vorm (v0.17): een mesh, met de maten uit de vormen erin (v0.18)
        print("\nVrije vorm (mesh), maten in mm (indicatief):")
        for d in result["dimensions"]:
            print(f"  {d['name']:24s} {d['measured']:9.2f}  (± {d['u95']:.2f})  {d.get('reason', '')}")
        if result["summary"].get("vormen"):
            print(f"\nVormen: {result['summary']['vormen']}")
        if result["warnings"]:
            print("\nWaarschuwingen:")
            for w in result["warnings"][:15]:
                print(f"  - {w}")
        names = [f for f in result.get("files", []) if f != "report.json"]
        print(f"\nUitvoer: {result['out_dir']} ({', '.join(names)})")
        return
    print("\nMaten (werkassenstelsel, mm):")
    for d in result["dimensions"]:
        flag = "gesnapt" if d["snapped"] else "gemeten"
        print(f"  {d['name']:24s} {d['value']:9.3f}  ({flag}; gemeten {d['measured']:.3f} ± {d['u95']:.3f})")
    if result["warnings"]:
        print("\nWaarschuwingen:")
        for w in result["warnings"][:15]:
            print(f"  - {w}")
    if result.get("summary", {}).get("draaideel"):  # een draaideel uit de vrije vorm (v0.19)
        print(f"\nDraaideel: {result['summary']['draaideel']}")
    if result.get("summary", {}).get("extrusiedeel"):  # een extrusiedeel uit de vrije vorm (v0.21)
        print(f"\nExtrusiedeel: {result['summary']['extrusiedeel']}")
    names = [f for f in result.get("files", ["model.step", "model.stl", "model.py", "report.html"]) if f != "report.json"]
    print(f"\nUitvoer: {result['out_dir']} ({', '.join(names)})")


if __name__ == "__main__":
    raise SystemExit(main())
