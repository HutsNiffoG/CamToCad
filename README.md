# Cam-to-CAD

Scan een fysiek onderdeel met de camera van je telefoon en krijg een bewerkbaar CAD-model terug: een schone B-rep in STEP én een parametrisch model (CadQuery-script met benoemde maten).

**Status:** route A (lokaal en volledig open source, geen cloud) werkt (v0.23) voor platte 2,5D-onderdelen met doorgaande gaten (ook verzonken, met een kleine faas of met een kamerboring) en blinde gaten, sleuven en rechthoekige uitsparingen, ook zwarte, witte en gekleurde, en met een afgeschuinde of afgeronde bovenrand rondom of een rechte trede. Getest op synthetische scans, ook met storingen uit echte foto's. Foto's mogen JPG of HEIC zijn, zo van de telefoon; kleur telt mee als bewijs voor het object, en foto's van een andere lens of met zoom worden herkend. De maten worden op subpixelniveau op de randen gefit, met de rand uit de grijswaarden en de kleur zelf, in lineair licht: de scan leert uit de mat hoe de telefoon de foto bewerkt (toonkromme, ook per stuk beeld zoals bij HDR, verscherping en onscherpte). Elke maat krijgt een eigen U95, afgesteld op 95% dekking. Past een onderdeel niet in het model, of is een gat in de foto's niet goed te zien, dan meldt de scan dat in plaats van stil een fout model of een te krappe U95 te leveren. De eerste echte fotoset leerde vooral dat het onderdeel tijdens de scan moet blijven liggen; dat wordt gecontroleerd, en sinds v0.12 wordt ook een klein duwtje herkend en gecorrigeerd. Een harde slagschaduw, een ander voorwerp op de mat of een vorm die het model mist, worden gemeld. Sinds v0.13 wijst een livecamera in de browser de weg tijdens het fotograferen en maakt hij zelf de foto's (via https op je eigen netwerk). Sinds v0.14 komen dunne en witte onderdelen (zoals een bankpas) en een donker onderdeel naast een harde slagschaduw nauwkeuriger uit, hangt de kleinste afronding die de scan herkent af van de onscherpte van de foto's, en tellen bewogen foto's minder zwaar in de kalibratie. Sinds v0.15 is er een installer (één programmabestand per besturingssysteem, zonder Python), controleert `camtocad doctor` de installatie, rekent de pixelfit ~3× sneller, en is de server robuuster: een afgebroken upload gaat vanzelf verder, er is een opslaggrens, oude foto's kunnen worden opgeruimd, en de server is alleen met `--lan` vanaf je telefoon bereikbaar. Sinds v0.16 ziet de livecamera het onderdeel zelf, legt hij een ring met de dekking per richting rond het onderdeel over het beeld, met pijlen en meters, en kan hij de aanwijzingen uitspreken (de stem staat standaard uit). Bovenin het beeld staat één korte aanwijzing met een pictogram; tik erop voor de uitleg. Sinds v0.16.3 meldt de scan een mat die te klein in beeld is en foto's met de groothoeklens (0,6×), en heeft de livecamera een knop Lens; dat leerde de tweede echte fotoset. Sinds v0.16.4 zegt de scan het als een onderdeel niet plat is. Het gereedschap om met echte foto's en schuifmaatmetingen te valideren is klaar, ook in de browser ([Fase 0](docs/FASE-0.md)); de meetset zelf volgt. Sinds v0.17 wordt een onderdeel dat niet plat is (een nietmachine, een liggend draaideel, een beugel met een opstaande flens) een vrije vorm: een mesh van de vorm (STL en 3MF) met de buitenmaten, uit de silhouetten en stereo; nauwkeurig als het onderdeel wat textuur heeft en de foto's goed belicht zijn, grof zonder textuur. Sinds v0.18 herkent de scan in die mesh de vlakken, cilinders (boringen, assen, afrondingen) en bollen, met hun maten (diameters, diktes, afstanden), en zet ze als referentiegeometrie in een STEP-bestand om in een CAD-programma op te schetsen en te meten. Sinds v0.19 wordt een draaideel (een as, pen of knop, liggend of staand) een parametrisch model, net als een plat onderdeel: per trap een diameter en een lengte, gesnapt naar hele of halve mm, en de fazen aan de uiteinden. Sinds v0.20 ook zonder textuur: dan wordt het profiel rechtstreeks op de silhouetten gefit, even precies als met textuur. Sinds v0.21 wordt ook een extrusiedeel (een L-beugel, een U- of T-profiel: een profiel uitgetrokken langs een as) een parametrisch model, met de doorgaande gaten op de silhouetten gefit. Sinds v0.22 komt ook een gat dat de vrije vorm niet herkende (door een staande wand) in het model, als de foto's erdoor de mat zien. Sinds v0.23 kan het profiel afgeronde hoeken hebben, ook de bochten van gebogen plaatwerk.

## Snel starten

Zonder Python: download het programmabestand voor Windows, macOS of Linux en dubbelklik erop; de eerste start installeert de rest (zie [Installeren](docs/ROUTE-A.md#installeren)). Of vanuit de broncode:

```bash
uv sync --locked --extra server   # precies de geteste versies (uv.lock); of: python -m venv .venv && pip install -e ".[server]"
. .venv/bin/activate              # Windows: .venv\Scripts\activate
camtocad doctor                # de installatie controleren
camtocad demo                  # synthetische testscan: van foto's naar STEP, zonder camera
camtocad mat --formaat A4      # printbare kalibratiemat (PDF); ook A3 en Letter
camtocad server --lan          # telefoon via wifi (scan de QR-code): livecamera met aanwijzingen, of foto's uploaden
camtocad controleer <map>      # of via de opdrachtregel: fotoset controleren (mat, scherpte, dekking) ...
camtocad scan <map>            # ... en verwerken (--meetlijn 99.6 99.8 corrigeert de printschaal in X en Y)
camtocad scan <map> --vorm vrij   # niet plat: mesh (STL, 3MF) + vlakken en cilinders (STEP); een draaideel als model
camtocad valideer <map>        # scans vergelijken met schuifmaatmetingen (docs/FASE-0.md)
```

Gaat er iets mis, kijk dan in `<uitvoer>/debug/` (zie [Als het niet lukt](docs/ROUTE-A.md#als-het-niet-lukt)).

## Documentatie

- [Route A — gebruik, werking, resultaten en beperkingen](docs/ROUTE-A.md)
- [Route A — verbeterpunten](docs/ROUTE-A-VERBETERPUNTEN.md): stresstests, codereview en stand van de techniek (2026), geprioriteerd, met wat er in v0.2–v0.19 al is opgelost.
- [Stresstests](docs/STRESSTEST.md): `camtocad stresstest`, gerenderde scans met storingen uit echte foto's, en twee versies per maat vergelijken met de waarheid.
- [Fase 0 — meten met echte foto's](docs/FASE-0.md): meetset maken, fotograferen (ook met de livecamera), metingen invullen in de browser of in `maten.json`, `camtocad valideer`, en delen zonder foto's.
- [Architectuurdocument](docs/ARCHITECTURE.md) — user journey en schaalkalibratie, technische stack, 3D-reconstructie, de mesh-to-parametric pipeline, edge cases, validatie en roadmap.
- [Haalbaarheidsanalyse: volledig open source en zonder cloudkosten](docs/OPEN-SOURCE-LOKAAL.md)
