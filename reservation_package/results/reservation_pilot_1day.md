# Reservatie met voorspelde vraag: resultaten

Seed 42. Dev-dagen (rho kiezen): 1. Validatiedagen: 1. Criterium voor rho: gewogen dekking (1000/100/10/1) op de dev-dagen. Toegewezen betekent: verwachte aankomst voor de deadline. Responstijden zijn alleen over toegewezen incidenten.

## Keuze van rho (dev-dagen)

| Voorspeller | rho | gewogen dekking | Critical-dekking |
|---|---|---|---|
| geen (basislijn) | 0 | 0.2591 | 0.182 |
| block | 5000 (gekozen) | 0.2430 | 0.164 |
| block | 100000 | 0.2339 | 0.145 |
| mlp | 5000 (gekozen) | 0.2430 | 0.164 |
| mlp | 100000 | 0.2339 | 0.145 |

## Validatiedagen

| Variant | rho | gewogen dekking | Critical dekking | Critical resp. (s) | High dekking | High resp. (s) | Medium dekking | Medium resp. (s) | Low dekking | Low resp. (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 0.3948 | 16/45 = 0.356 | 261.0 | 52/106 = 0.491 | 439.3 | 135/162 = 0.833 | 623.9 | 64/66 = 0.970 | 604.6 |
| block | 5000 | 0.3307 | 12/45 = 0.267 | 263.5 | 55/106 = 0.519 | 430.4 | 138/162 = 0.852 | 624.7 | 63/66 = 0.955 | 635.4 |
| mlp | 5000 | 0.3307 | 12/45 = 0.267 | 263.5 | 55/106 = 0.519 | 430.4 | 138/162 = 0.852 | 624.7 | 63/66 = 0.955 | 635.4 |

## Gepaarde verschillen per dag (validatie, tegenover basislijn)

| Variant | maat | gem. verschil | st.fout | dagen beter | dagen slechter | dagen |
|---|---|---|---|---|---|---|
| block (rho 5000) | gewogen dekking | -0.0641 | nan | 0 | 1 | 1 |
| block (rho 5000) | Critical-dekking | -0.0889 | nan | 0 | 1 | 1 |
| mlp (rho 5000) | gewogen dekking | -0.0641 | nan | 0 | 1 | 1 |
| mlp (rho 5000) | Critical-dekking | -0.0889 | nan | 0 | 1 | 1 |
