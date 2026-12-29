# Stresstests

De stresstests laten zien waar de verwerking breekt. Elke test is een gerenderde scan van een bekend onderdeel op de mat, met storingen zoals in echte foto's. De maten uit de scan worden vergeleken met de waarheid. Ze zeggen niet hoe nauwkeurig echte foto's zijn: dat moet [Fase 0](FASE-0.md) uitwijzen. Wel laten ze zien of een verandering iets beter of slechter maakt. De uitkomsten per versie staan in [ROUTE-A-VERBETERPUNTEN.md](ROUTE-A-VERBETERPUNTEN.md) (§3e–§3n).

## Draaien

```bash
camtocad stresstest --lijst                           # de scenario's
camtocad stresstest basis donker --uit run1           # twee scenario's
camtocad stresstest --uit run1 --cache scans --parallel 3   # alle scenario's, drie tegelijk
camtocad stresstest blauw grijs_kleur --grijs --uit run1_grijs   # kleurscans als grijsbeelden (controle)
camtocad stresstest --vergelijk run0 run1             # twee runs naast elkaar, met de waarheid
```

- Per scenario 46 foto's van 1600 × 1200 pixels: drie ringen schuine foto's (35°, 55° en 72°) en zes van boven, uit de hand (afstand, richting en draaiing wisselen). Er zit ruis in, JPEG, vignettering en verscherping. Per scenario komt daar één ding bij, bijvoorbeeld:
  - een slagschaduw of een handschaduw;
  - een toonkromme zoals van een telefoon (sRGB), ook met lokale toonbewerking (HDR);
  - een zwart, wit of gekleurd onderdeel;
  - weinig lage foto's;
  - een onderdeel dat halverwege even is aangestoten (0,6 of 2,5 mm), of een kleine inham in de rand (v0.12);
  - een bankpas als referentie, 0,76 mm dun, grijs en wit (v0.13);
  - een klein donker plaatje naast zijn slagschaduw, een blok met twee scherpe hoeken en twee afrondingen R1 (scherp
    en onscherp), en een scan waarin een derde van de foto's bewogen is (v0.14).
  - onderdelen die niet plat zijn (v0.17, `vrij_*`, met `--vorm vrij`): een L-beugel met een opstaande flens, een vorm zoals een nietmachine en een liggend draaideel, met textuur (vlekken van ~2 mm), en een koepel zonder textuur. De maten zijn dan de buitenmaten van de mesh (`lengte (X)`, `breedte (Y)`, `hoogte (Z)`), met een indicatieve onzekerheid; de koepel laat de grens van alleen silhouetten zien (de bovenkant ~5 mm te hoog). Sinds v0.18 komen daar de maten uit de herkende vormen bij (`boring 1 Ø`, `as 2 Ø`, `afronding 1 R`, `dikte 1`, `afstand 3`, `opening 1`); de waarheid per onderdeel is een lijst mogelijke waarden per soort, en `--vergelijk` neemt de dichtstbijzijnde (binnen 1,5 mm, anders telt de maat niet). In de samenvatting heten ze `vorm Ø/R` en `vorm afstand`. Sinds v0.19 wordt de liggende as (`vrij_as`) een draaideel, en is er een staand draaideel met een faas (`draai_staand`); hun maten (`diameter 1`, `lengte 2`, `totale lengte`, `faas eind`) heten in de samenvatting `draaideel`. Sinds v0.20 staan ze er ook zonder textuur (`draai_glad_as`, `draai_glad_staand`): dan meet de stereo niets en wordt het profiel rechtstreeks op de silhouetten gefit. Sinds v0.21 wordt de L-beugel (`vrij_beugel`) een extrusiedeel; zijn maten (`x 1`, `z 2`, `lengte`, `gat 1 Ø`) heten in de samenvatting `extrusiedeel`, de plaats van een gat (`gat 1 x`) `positie`. Sinds v0.22 komt met 46 foto's ook het gat in de flens erbij (`gat 2 Ø`, `gat 2 z`), dat de vrije vorm niet herkent. Sinds v0.23 is er een gebogen plaatbeugel met textuur (`vrij_plaatbeugel`): een extrusiedeel met twee bochten (`R 1`, `R 2`) en een gat. Sinds v0.25 is er de liggende as met een dwarsgat Ø 5 rechtop door de trap Ø 20 (`draai_dwarsgat`, met textuur): een draaideel met `dwarsgat 1 Ø` en `dwarsgat 1 plaats`, dat de vrije vorm niet herkent maar de foto's van boven erdoor zien. Sinds v0.27 is er de liggende as met een faas van 1,5 mm op beide randen van de kraag, met en zonder textuur (`draai_faas`, `draai_glad_faas`): de maten `faas grens 1` en `faas grens 2`. Sinds v0.28 de liggende as met een ronde kraagrand R2 en een holle afronding R2 in de binnenhoek, met textuur (`draai_afronding`): `afronding grens 1` en `holle afronding grens 2`.
- `naam:zaad` draait een scenario met een ander zaad: andere ruis en andere poses. De uitvoer heet dan `naam_zaad`.
- `--cache MAP` bewaart de gerenderde foto's. Een volgende run gebruikt ze opnieuw, en dan vergelijk je twee versies op precies dezelfde foto's. Renderen kost 20–60 s per scenario.
- Eén scenario kost 1–4 minuten op een gewone CPU met 4 kernen (v0.15, twee tegelijk), en ~5 GB geheugen. Kies `--parallel` naar het geheugen: met 16 GB is 2 tegelijk veilig; bij 3 tegelijk schoot de kernel in v0.12 soms een proces af (dan stopt de hele run met `BrokenProcessPool`, en draai je de ontbrekende scenario's opnieuw). Alle 58 scenario's kosten zo ~45–75 minuten, afhankelijk van de machine (v0.15; v0.14 ~1,4× zo lang).
- De cijfers in ROUTE-A-VERBETERPUNTEN.md zijn gedraaid met `OMP_NUM_THREADS=1`, met de foto's uit de cache. Kalibratie en poses rekenen met één thread, dus op dezelfde machine geeft een scan bij herhaling dezelfde maten. Op een andere machine (een andere processor) kan de kalibratie in de laatste cijfers verschillen (~1e-7 px in de brandpuntsafstand), en dat werkt door: meestal 0,001–0,02 mm, bij maten met een ruime U95 tot ~0,1 mm (v0.15, §3o). Vergelijk twee versies daarom op dezelfde machine: draai de oude versie zo nodig opnieuw, bijvoorbeeld vanuit een `git worktree` met `PYTHONPATH=<worktree>/src`.

## Uitvoer

Per scenario komt er een map met:

- `resultaat/`: wat `camtocad scan` ook maakt (`model.step`, `report.html`, `report.json`, `debug/`);
- `foto_*.jpg`: een paar van de gerenderde foto's;
- `stress.json`: status, rekentijd, de maten, de waarheid, het scenario en het log van de verwerking.

## Vergelijken

`camtocad stresstest --vergelijk OUD NIEUW` geeft per scenario en per maat:

- de gemeten waarde en de fout ten opzichte van de waarheid;
- de U95 zonder de printschaal. Een gerenderde mat heeft een exacte schaal, dus die term hoort hier niet bij. Tussen haakjes staat de U95 uit het rapport;
- de fout van de oude run;
- of de maat gesnapt is, en of de snap klopt;
- `<-- buiten U95` als de fout groter is dan de U95.

Onderaan volgen de dekking, de fouten en de snaps voor alle scans samen, en apart voor de scans zonder waarschuwing "onbetrouwbaar". Daarna dezelfde cijfers per soort maat: hoogte, lengte, gat, verzinking, kamerboring, blind gat, sleuf, positie, afronding, bovenrand en trede.

## In CI

Een kleine stresstest draait in CI als eigen taak, naast de gewone tests: `pytest -m stress`. Dat is het scenario "realistisch" met 20 foto's in plaats van 46. Alle maten moeten binnen hun U95 vallen, en buitenmaten, hoogte en gaten binnen 0,1 mm. Lokaal duurt dat ~2,5 minuut. De volledige set draait niet in CI: die duurt te lang en vraagt te veel geheugen.
