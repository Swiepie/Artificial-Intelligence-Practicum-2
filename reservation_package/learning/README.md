# Leercomponent: vraagvoorspelling en reservatie

Reproduceerbaar, alle seeds vast (seed 42, init-seed 0).

1. Trainen en evalueren van de classificator (numpy; `--backend torch` voor PyTorch):
   `python -m learning.train_demand --seed 42 --train-days 96 --dev-days 16 --val-days 24 --hidden 16 32 64 --out models/demand_h900 --report results/demand_classifier.md`
2. Controle torch tegenover numpy: `python -m pytest tests/test_torch_parity.py -q`
3. Vergelijking in de CSP (hervatbaar, `--workers` voor parallelle dagen):
   `python -m learning.compare_policies --model-dir models/demand_h900 --workers 4 --out results/reservation_experiment`
4. Tests: `python -m pytest tests/test_demand_learning.py tests/test_reservation.py -q`

Wat vastligt tijdens de evaluatie: gewichten en normalisatie (`models/.../config.json`), de spec
(H = 900 s, vensters 5/15 min, blokken 30 min), het blokgemiddelde uit de fit-dagen en de gekozen rho.
Alleen reeds vrijgegeven incidenten en het openbare rooster gaan de voorspeller in.
