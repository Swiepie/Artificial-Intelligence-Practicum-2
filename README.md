# Artificial-Intelligence-Practicum-2

## Het demandmodel trainen

Voer de training vanuit de repository-root uit in PowerShell. De opdracht
genereert de synthetische dagen zelf, traint modellen met 16, 32 en 64 verborgen
neuronen en kiest het model op basis van dev-log-loss. De standaardbackend is
NumPy; voeg `--backend torch` toe om PyTorch te gebruiken.

```powershell
.\.venv\Scripts\python.exe -m deep_learning.learning.train_demand `
  --seed 42 --train-days 96 --dev-days 16 --val-days 24 `
  --hidden 16 32 64 `
  --out deep_learning\models\demand_h900 `
  --report deep_learning\results\demand_classifier.md
```

De opdracht schrijft de geselecteerde modelgewichten, configuratie en metrics
naar `deep_learning\models\demand_h900` en het trainingsrapport naar
`deep_learning\results\demand_classifier.md`. Als de uitvoermap al een model
bevat, worden de bestanden daarin vervangen. Dit is dus ook de opdracht om het
opgeslagen model opnieuw te trainen. Gebruik andere uitvoerpaden als je het
bestaande model wilt behouden.

## De deep-learningtests uitvoeren

Voer vanuit de repository-root in PowerShell alle tests voor de
deep-learningcomponent uit:

```powershell
.\.venv\Scripts\python.exe -m pytest deep_learning\tests -q
```

Dit test onder meer de vraagfeatures, trainingspipeline, reserveringslogica en
integratie. Om alleen de test uit te voeren die PyTorch met NumPy vergelijkt
(PyTorch moet daarvoor geïnstalleerd zijn):

```powershell
.\.venv\Scripts\python.exe -m pytest deep_learning\tests\test_torch_parity.py -q
```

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

Model en preprocessing staan in `deep_learning/models/demand_h900/`:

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
  --model-dir deep_learning\models\demand_h900 `
  --rho 1000000
```

Om een baseline zonder de geleerde reserveringskosten te draaien:

```powershell
.\.venv\Scripts\python.exe run.py `
  "Assignment_2\Assignment_2_Emergency_Response\Quickstart\Scenario1" `
  --no-demand-model
```

## Code in `deep_learning`, per bestand

De map bevat de aangepaste CSP-simulator en de vraagvoorspelling. De voorspeller
schat vraag per skill; de CSP blijft verantwoordelijk voor de incident-
respondertoewijzing.

### Simulator en CSP-integratie

- [`algorithms/simulation.py`](deep_learning/algorithms/simulation.py) voert de
  tijdlus uit, geeft incidenten vrij wanneer ze bekend worden, roept de CSP aan
  en stuurt uitsluitend al vrijgegeven incidenten naar de voorspeller.
- [`algorithms/allocation.py`](deep_learning/algorithms/allocation.py) bouwt
  haalbare incident-respondercombinaties en bevat de greedy- en CSP-allocators.
  Het controleert onder meer vereiste skills, diensttijden en deadlines.
- [`algorithms/reservation.py`](deep_learning/algorithms/reservation.py) rekent
  de extra reserveringskost uit. Die beschermt een skill wanneer de responder
  de laatste vrije, dienstdoende houder ervan is, gewogen met de voorspelde
  kans op toekomstige vraag.
- [`algorithms/__init__.py`](deep_learning/algorithms/__init__.py) markeert de
  algoritmenmap als Python-package.
- [`__init__.py`](deep_learning/__init__.py) markeert `deep_learning` als
  importeerbare Python-package.

### Vraagfeatures, modellen en training

- [`learning/demand_features.py`](deep_learning/learning/demand_features.py)
  definieert de incident- en roostertypen, maakt invoerkenmerken en labels en
  bouwt de trainingsdagen. De kenmerken gebruiken alleen informatie die op het
  voorspeltijdstip beschikbaar is.
- [`learning/numpy_mlp.py`](deep_learning/learning/numpy_mlp.py) implementeert
  de MLP, sigmoid-uitvoer, binary cross-entropy, backpropagation en de
  trainingslus met minibatches.
- [`learning/torch_backend.py`](deep_learning/learning/torch_backend.py)
  biedt de alternatieve PyTorch-trainingsbackend en zet de getrainde parameters
  om naar het NumPy-modelformaat.
- [`learning/train_demand.py`](deep_learning/learning/train_demand.py)
  genereert de trainings-, dev- en validatiedagen, traint kandidaatmodellen,
  kiest een model en schrijft de modelbestanden en trainingsrapportage.
- [`learning/forecasters.py`](deep_learning/learning/forecasters.py) laadt het
  opgeslagen MLP-model en biedt de runtime-interface voor MLP- en
  controlevoorspellers. De oracle-variant is uitsluitend voor diagnostiek.
- [`learning/baselines.py`](deep_learning/learning/baselines.py) bevat
  eenvoudige constante en tijdsblokgemiddelde classificatiebaselines.
- [`learning/metrics.py`](deep_learning/learning/metrics.py) berekent
  log-loss, Brier-score, AUC en samenvattingen voor voorspellingen.
- [`learning/compare_policies.py`](deep_learning/learning/compare_policies.py)
  voert reproduceerbare CSP-vergelijkingen uit voor de baseline en
  voorspellers, kiest optioneel `rho` op dev-data en schrijft de rapportage.
- [`learning/__init__.py`](deep_learning/learning/__init__.py) markeert
  `learning` als subpackage.
- [`learning/README.md`](deep_learning/learning/README.md) beschrijft de
  trainings-, vergelijkings- en diagnostische commando's.

### Opgeslagen model en tests

- [`models/demand_h900/model.npz`](deep_learning/models/demand_h900/model.npz)
  bevat de opgeslagen MLP-parameters.
- [`models/demand_h900/config.json`](deep_learning/models/demand_h900/config.json)
  beschrijft de gekozen architectuur, features, normalisatie en
  trainingsinstellingen.
- [`models/demand_h900/metrics.json`](deep_learning/models/demand_h900/metrics.json)
  bevat de opgeslagen modelmetrics.
- [`tests/test_demand_learning.py`](deep_learning/tests/test_demand_learning.py)
  test features, labels, metrics en de NumPy-trainingspipeline.
- [`tests/test_torch_parity.py`](deep_learning/tests/test_torch_parity.py)
  test dat PyTorch en NumPy dezelfde modelberekeningen en trainingsstap geven.
- [`tests/test_reservation.py`](deep_learning/tests/test_reservation.py)
  test de CSP-reserveringskost, de voorspellerintegratie en de
  vergelijkingspipeline.
- [`tests/conftest.py`](deep_learning/tests/conftest.py) bevat gedeelde
  fixtures voor de deep-learningtests.
