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
