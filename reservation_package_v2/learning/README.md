# Leercomponent: vraagvoorspelling en reservatie

Voer de train- en vergelijkingsopdrachten uit vanuit de repository-root met de
volledige module naam hieronder. Voer de tests uit vanuit `reservation_package_v2`.

Reproduceerbaar, alle seeds vast (seed 42, init-seed 0).

1. Trainen en evalueren van de classificator (numpy; `--backend torch` voor PyTorch):
   `python -m reservation_package_v2.learning.train_demand --seed 42 --train-days 96 --dev-days 16 --val-days 24 --hidden 16 32 64 --out reservation_package_v2/models/demand_h900 --report reservation_package_v2/results/demand_classifier.md`
2. Tests voor features, training, reservatie en vergelijking:
   `python -m pytest reservation_package_v2/tests -q`
3. Controle torch tegenover numpy (als PyTorch geïnstalleerd is):
   `python -m pytest reservation_package_v2/tests/test_torch_parity.py -q`
4. Vergelijking in de CSP (hervatbaar, `--workers` voor parallelle dagen). Voorspellers: block, mlp,
   const (basiskans, controle), ones (p = 1, vaste regel, controle). Stappen: dev (rho kiezen),
   val (seed 42), seeds (10 nieuwe generatorseeds, standaard 6 validatiedagen per seed):
   `python -m reservation_package_v2.learning.compare_policies --model-dir reservation_package_v2/models/demand_h900 --workers 4 --out reservation_package_v2/results/reservation_experiment`
   Opties: `--until dev|val|seeds`, `--eval-days 24` (volledige dagen per seed), `--rhos ...`, `--eval-seeds ...`.
   Pas voor een gevoeligheidsanalyse de CSP-gewichten aan met
   `--priority-weights CRITICAL HIGH MEDIUM LOW` (standaard `1000 100 10 1`).
Wat vastligt tijdens de evaluatie: gewichten en normalisatie (`models/.../config.json`), de spec
(H = 900 s, vensters 5/15 min, blokken 30 min), het blokgemiddelde uit de fit-dagen en de gekozen rho.
Alleen reeds vrijgegeven incidenten en het openbare rooster gaan de voorspeller in.

5. **Diagnostische oracle-test (alleen dev):** om te testen of betere
   voorkennis überhaupt de reserveringsregel kan helpen, voer je uit:

   ```sh
   python -m reservation_package_v2.learning.compare_policies \
     --model-dir reservation_package_v2/models/demand_h900 \
     --oracle-diagnostic --workers 4 \
     --out reservation_package_v2/results/oracle_diagnostic
   ```

   Dit vergelijkt op alle 16 dev-dagen de CSP-baseline en `mlp`, `ones` en
   `oracle` bij `rho=1000`, `20000` en `300000`. De oracle gebruikt bewust alle
   incidenten van de betreffende dag, inclusief nog niet vrijgegeven
   incidenten, en geeft per skill het exacte label voor de komende 900 seconden.
   Het labelvenster is beperkt tot de incidenten van die gegenereerde 12-uursdag;
   voor de laatste 15 minuten ontbreken rijen van een eventuele volgende dag.
   Dit is data-leakage met opzet voor deze bovengrensdiagnose, dus geen geldige
   operationele voorspeller. De diagnostische optie is beperkt tot dev en
   overschrijft `--until`, `--kinds` en `--rhos`; de standaardruns blijven
   causaal en kunnen de oracle niet kiezen. Resultaten komen in een aparte
   outputmap en worden hervatbaar in `results.jsonl` opgeslagen. Gebruik voor
   elke configuratie een nieuwe map om verwarring met eerder opgeslagen
   resultaten te vermijden.

   Lees `report.md` eerst bij dezelfde rho's: staat oracle duidelijk boven
   `ones` en MLP, dan lijkt voorspelnauwkeurigheid relevant; liggen ze dicht
   bij elkaar en bij de baseline, dan helpt zelfs deze perfecte voorkennis
   weinig voor de huidige "laatste vrije houder"-regel. De oracle is alleen een
   bovengrens voor die reserveringsregel, niet voor alle mogelijke allocaties.
   Draai pas daarna validation of extra seeds als dev een duidelijk verschil
   laat zien. Vermeld expliciet in je verslag dat de oracle toekomstdata ziet.

   De huidige run staat in
   `reservation_package_v2/results/oracle_diagnostic/report.md` met 160 dag-run
   combinaties opgeslagen in `results.jsonl` (16 dev-dagen, drie voorspellers
   maal drie rho's plus baseline). Op de dev-set was de beste geteste
   gewogen dekking voor MLP `0.3365` (rho `300000`), voor `ones` `0.3402`
   (rho `300000`) en voor oracle `0.3331` (rho `20000`); de baseline was
   `0.3171`. De oracle lag bij rho `1000` vrijwel gelijk aan `ones`, was bij
   `20000` maar iets hoger op gewogen dekking (`0.3331` tegen `0.3322`), en
   was bij `300000` duidelijk lager (`0.3247` tegen `0.3402`). In deze proef
   levert de exacte toekomstlabel dus geen duidelijke winst boven de vaste
   `ones`-regel op voor deze reservatiestraf. Dit is alleen een dev-diagnose
   waarop rho is gekozen; er is op basis hiervan geen oracle-validation- of
   seed-run uitgevoerd.
