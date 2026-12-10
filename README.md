# Artificial-Intelligence-Practicum-2

## Een scenario uitvoeren met CSP en het vraagmodel

Het startscript `run.py` voert een scenario uit met de CSP-simulator. Standaard
laadt het de getrainde demand-MLP en gebruikt de voorspellingen als
reserveringskosten in de CSP. De MLP vervangt de CSP-toewijzer dus niet.

Voer de commando's in PowerShell uit vanuit de repository-root. Genereer
eenmalig een voorbeeldscenario voor Assignment 2:

```powershell
.\.venv\Scripts\python.exe Assignment_2\Assignment_2_Emergency_Response\incident_generator.py `
  --seed 42 --split validation `
  --output Assignment_2\Assignment_2_Emergency_Response\Quickstart\Scenario1
```

Voer het scenario daarna uit:

```powershell
.\.venv\Scripts\python.exe run.py `
  "Assignment_2\Assignment_2_Emergency_Response\Quickstart\Scenario1"
```

Voor een bestaand scenario geef je het pad naar de scenariomap op. Het scenario
moet de Assignment 2-bestanden bevatten, waaronder `shifts.csv`. Standaard
schrijft het script `plan.json` en `statistics.txt` naar de scenariomap; gebruik
`--output-dir` voor een andere uitvoermap.

De console toont de omvang van de stad en het scenario, het aantal toegewezen
en niet-toegewezen incidenten, hoeveel verschillende responders zijn ingezet
van het totale rooster, het aantal inzetten per gebruikte responder en de
toewijzingen per prioriteit.

### Het getrainde model

Model en preprocessing staan in `reservation_package_v2/models/demand_h900/`:

- `model.npz`: de MLP-gewichten;
- `config.json`: geselecteerde architectuur, features, normalisatie en
  trainingsinstellingen;
- `metrics.json`: de trainings- en validatiemetrics.

Het huidige model is `mlp_16`, gekozen uit modellen met 16, 32 en 64 neuronen
op basis van dev-log-loss. Het is met NumPy getraind met seed 42 en init-seed 0:
96 trainingsdagen (80 fit- en 16 dev-dagen) en 24 validatiedagen. De standaard
reserveringsfactor is `rho=1.000.000`, zoals in de huidige experimentconfiguratie.
Je kunt de modelmap en `rho` aanpassen:

```powershell
.\.venv\Scripts\python.exe run.py `
  "Assignment_2\Assignment_2_Emergency_Response\Quickstart\Scenario1" `
  --model-dir reservation_package_v2\models\demand_h900 `
  --rho 1000000
```

Om een baseline zonder de geleerde reserveringskosten te draaien:

```powershell
.\.venv\Scripts\python.exe run.py `
  "Assignment_2\Assignment_2_Emergency_Response\Quickstart\Scenario1" `
  --no-demand-model
```

## Het demandmodel opnieuw trainen

De training genereert de synthetische dagen zelf. Voer dit uit vanuit de
repository-root:

```powershell
.\.venv\Scripts\python.exe -m reservation_package_v2.learning.train_demand `
  --seed 42 --train-days 96 --dev-days 16 --val-days 24 `
  --hidden 16 32 64 `
  --out reservation_package_v2\models\demand_h900 `
  --report reservation_package_v2\results\demand_classifier.md
```

Dit schrijft een model, configuratie en metrics naar de map achter `--out`.
Als die map al een model bevat, worden de modelbestanden vervangen. De
uitgebreide trainings- en vergelijkingsinstructies staan in
[`reservation_package_v2/learning/README.md`](reservation_package_v2/learning/README.md).

## Hoe controleren we of het neurale netwerk werkt?

We controleren twee verschillende dingen: of de MLP incidentvraag kan
voorspellen, en of die voorspellingen de CSP-uitkomsten beïnvloeden.

1. **Voorspellingskwaliteit:** op de validatiedagen vergelijken we de MLP met
   een constante kans, een gemiddelde per tijdsblok en logistische regressie.
   We bekijken log-loss en Brier-score (lager is beter) en AUC (hoger is
   beter). In de huidige meting had `mlp_16` op validatie log-loss `0.4726`,
   Brier `0.1543` en AUC `0.747`. Logistische regressie scoorde respectievelijk
   `0.4733`, `0.1546` en `0.746`; het blokgemiddelde `0.4730`, `0.1545` en
   `0.744`. De MLP voorspelt dus beter dan de constante controle, maar de
   verbetering ten opzichte van de sterkere eenvoudige baselines is klein.
   Details staan in
   [`reservation_package_v2/results/demand_classifier.md`](reservation_package_v2/results/demand_classifier.md).
2. **Effect in de CSP:** we voeren de CSP met en zonder reserveringskosten uit
   op dezelfde incidentdagen en vergelijken de dekking per prioriteit. Op de
   24 validation-dagen met seed 42 was de gewogen dekking `0.3195` met MLP
   tegenover `0.3090` voor de CSP-baseline; Critical-dekking was `0.257`
   tegenover `0.244`. Op de aanvullende 60 dagen (seeds 1–10, zes dagen per
   seed; rho niet opnieuw gekozen) was het verschil veel kleiner: gewogen
   dekking `0.3113` met MLP tegenover `0.3110` baseline en Critical-dekking
   `0.250` tegenover `0.248`. De gepaarde tekentoetsen op die 60 dagen geven
   geen duidelijk bewijs van een betrouwbaar verschil (respectievelijk
   `p=0.699` en `p=0.480`). Het resultaat bevestigt dat de MLP in de CSP-loop
   wordt gebruikt, maar toont geen robuuste operationele winst aan.
   Details staan in
   [`reservation_package_v2/results/reservation_experiment/report.md`](reservation_package_v2/results/reservation_experiment/report.md).
3. **Diagnostische oracle:** op dezelfde 16 dev-dagen testten we `mlp`, de
   vaste controle `ones` (`p=1` per skill) en een oracle die bewust de volledige
   toekomstige incidentdag ziet, bij `rho=1.000`, `20.000` en `300.000`.
   Beste gewogen dekking was respectievelijk `0.3365`, `0.3402` en `0.3331`;
   de CSP-baseline was `0.3171`. De perfecte dagvoorkennis versloeg de vaste
   `ones`-regel dus niet op de gekozen dev-score. Dat wijst erop dat de
   beperking niet alleen aan de MLP-voorspelfout ligt, maar is geen algemene
   bovengrens voor andere allocatieregels. De oracle lekt opzettelijk toekomst
   en is uitsluitend diagnostisch; hij wordt niet gebruikt in `run.py`.
   Details: [`reservation_package_v2/results/oracle_diagnostic/report.md`](reservation_package_v2/results/oracle_diagnostic/report.md)
   en de reproduceerbare opdracht staat in
   [`reservation_package_v2/learning/README.md`](reservation_package_v2/learning/README.md).

De eerste vergelijking stemde `rho` af op de dev-dagen (16 dagen) met de
gewogen dekkingsmaat `1000/100/10/1`; daarna is die waarde vastgezet op
`1.000.000` voor validatie en de extra seeds. De extra-seed-proef gebruikte
de `validation`-split met nieuwe seeds, niet de aparte `evaluation`-split uit
de opdracht-README. Beschouw dit daarom als aanvullende validatie, niet als
een volledig onaangeraakte finale evaluatie. Voor een sterkere eindclaim moet
je eerst alle instellingen vastzetten en daarna de baseline en MLP op dezelfde,
ongebruikte `evaluation`-dagen draaien.

De oracle-test is bewust alleen op dev uitgevoerd: er was geen duidelijke
indicatie dat oracle de `ones`-controle verbetert. De toekomstziende oracle
scores mogen niet worden gepresenteerd als operationele testresultaten.
