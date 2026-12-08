# Reservatie met voorspelde vraag: resultaten

Master-seed 42. Dev-dagen (rho kiezen): 16. Validatiedagen: 24. Criterium voor rho: gewogen dekking (1000/100/10/1) op de dev-dagen. Toegewezen betekent: verwachte aankomst voor de deadline. Responstijden zijn alleen over toegewezen incidenten. CSP-prioriteitsgewichten (Critical/High/Medium/Low): 1000/100/10/1. Voorspellers: block = historisch gemiddelde per 30 minuten, mlp = getrainde MLP, const = basiskans per skill, ones = p = 1 (vaste regel).

## Keuze van rho (dev-dagen)

| Voorspeller | rho | gewogen dekking | Critical-dekking |
|---|---|---|---|
| geen (basislijn) | 0 | 0.3171 | 0.253 |
| block | 20000 | 0.3346 | 0.276 |
| block | 100000 | 0.3355 | 0.276 |
| block | 300000 | 0.3364 | 0.276 |
| block | 1e+06 (gekozen) (rand van het rooster) | 0.3385 | 0.278 |
| mlp | 20000 | 0.3309 | 0.271 |
| mlp | 100000 | 0.3364 | 0.277 |
| mlp | 300000 | 0.3365 | 0.276 |
| mlp | 1e+06 (gekozen) (rand van het rooster) | 0.3383 | 0.278 |
| const | 20000 | 0.3235 | 0.262 |
| const | 100000 | 0.3348 | 0.276 |
| const | 300000 | 0.3341 | 0.274 |
| const | 1e+06 (gekozen) (rand van het rooster) | 0.3401 | 0.280 |
| ones | 20000 | 0.3322 | 0.273 |
| ones | 100000 | 0.3400 | 0.280 |
| ones | 300000 (gekozen) | 0.3402 | 0.280 |
| ones | 1e+06 | 0.3337 | 0.279 |

## Validatiedagen (seed 42)

| Variant | rho | gewogen dekking | Critical dekking | Critical resp. (s) | High dekking | High resp. (s) | Medium dekking | Medium resp. (s) | Low dekking | Low resp. (s) | totaal toegewezen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 0.3090 | 337/1380 = 0.244 | 260.4 | 1540/2773 = 0.555 | 418.6 | 3212/3905 = 0.823 | 563.4 | 1643/1731 = 0.949 | 663.7 | 6732 |
| block | 1e+06 | 0.3173 | 351/1380 = 0.254 | 258.1 | 1548/2773 = 0.558 | 429.6 | 3131/3905 = 0.802 | 582.7 | 1622/1731 = 0.937 | 702.0 | 6652 |
| mlp | 1e+06 | 0.3195 | 354/1380 = 0.257 | 257.8 | 1557/2773 = 0.561 | 429.4 | 3119/3905 = 0.799 | 582.8 | 1620/1731 = 0.936 | 703.8 | 6650 |
| const | 1e+06 | 0.3203 | 355/1380 = 0.257 | 257.8 | 1560/2773 = 0.563 | 432.8 | 3129/3905 = 0.801 | 584.5 | 1618/1731 = 0.935 | 698.7 | 6662 |
| ones | 300000 | 0.3196 | 354/1380 = 0.257 | 260.6 | 1558/2773 = 0.562 | 432.9 | 3132/3905 = 0.802 | 584.7 | 1619/1731 = 0.935 | 698.0 | 6663 |

### Gepaarde verschillen per dag, tegenover basislijn

| Variant | maat | gem. verschil | st.fout | dagen beter | dagen slechter | gelijk | n | tekentoets p |
|---|---|---|---|---|---|---|---|---|
| block (rho 1e+06) | gewogen dekking | +0.0082 | 0.0066 | 18 | 6 | 0 | 24 | 0.023 |
| block (rho 1e+06) | Critical-dekking | +0.0102 | 0.0087 | 12 | 5 | 7 | 24 | 0.143 |
| mlp (rho 1e+06) | gewogen dekking | +0.0106 | 0.0072 | 19 | 5 | 0 | 24 | 0.007 |
| mlp (rho 1e+06) | Critical-dekking | +0.0125 | 0.0092 | 13 | 4 | 7 | 24 | 0.049 |
| const (rho 1e+06) | gewogen dekking | +0.0111 | 0.0073 | 15 | 9 | 0 | 24 | 0.307 |
| const (rho 1e+06) | Critical-dekking | +0.0128 | 0.0094 | 13 | 6 | 5 | 24 | 0.167 |
| ones (rho 300000) | gewogen dekking | +0.0103 | 0.0070 | 15 | 9 | 0 | 24 | 0.307 |
| ones (rho 300000) | Critical-dekking | +0.0120 | 0.0091 | 13 | 6 | 5 | 24 | 0.167 |

## Extra seeds (10 seeds, 60 dagen; rho niet opnieuw gekozen)

Seeds: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10; 6 validatiedagen per seed.

| Variant | rho | gewogen dekking | Critical dekking | Critical resp. (s) | High dekking | High resp. (s) | Medium dekking | Medium resp. (s) | Low dekking | Low resp. (s) | totaal toegewezen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 0.3110 | 841/3387 = 0.248 | 263.8 | 3718/6817 = 0.545 | 413.5 | 7989/9755 = 0.819 | 566.0 | 4198/4409 = 0.952 | 671.7 | 16746 |
| block | 1e+06 | 0.3114 | 847/3387 = 0.250 | 264.0 | 3695/6817 = 0.542 | 428.7 | 7798/9755 = 0.799 | 588.8 | 4165/4409 = 0.945 | 708.5 | 16505 |
| mlp | 1e+06 | 0.3113 | 847/3387 = 0.250 | 263.6 | 3690/6817 = 0.541 | 428.8 | 7797/9755 = 0.799 | 589.2 | 4164/4409 = 0.944 | 708.0 | 16498 |
| const | 1e+06 | 0.3107 | 844/3387 = 0.249 | 264.8 | 3700/6817 = 0.543 | 428.5 | 7778/9755 = 0.797 | 589.3 | 4163/4409 = 0.944 | 707.8 | 16485 |
| ones | 300000 | 0.3104 | 842/3387 = 0.249 | 265.0 | 3706/6817 = 0.544 | 428.9 | 7778/9755 = 0.797 | 589.0 | 4162/4409 = 0.944 | 707.1 | 16488 |

### Gepaarde verschillen per dag (alle seed-dag-eenheden samen)

| Variant | maat | gem. verschil | st.fout | dagen beter | dagen slechter | gelijk | n | tekentoets p |
|---|---|---|---|---|---|---|---|---|
| block (rho 1e+06) | gewogen dekking | +0.0016 | 0.0048 | 33 | 27 | 0 | 60 | 0.519 |
| block (rho 1e+06) | Critical-dekking | +0.0034 | 0.0060 | 27 | 21 | 12 | 60 | 0.471 |
| mlp (rho 1e+06) | gewogen dekking | +0.0014 | 0.0048 | 32 | 28 | 0 | 60 | 0.699 |
| mlp (rho 1e+06) | Critical-dekking | +0.0034 | 0.0060 | 28 | 22 | 10 | 60 | 0.480 |
| const (rho 1e+06) | gewogen dekking | +0.0007 | 0.0047 | 31 | 29 | 0 | 60 | 0.897 |
| const (rho 1e+06) | Critical-dekking | +0.0023 | 0.0059 | 27 | 22 | 11 | 60 | 0.568 |
| ones (rho 300000) | gewogen dekking | +0.0004 | 0.0047 | 30 | 30 | 0 | 60 | 1.000 |
| ones (rho 300000) | Critical-dekking | +0.0017 | 0.0059 | 26 | 22 | 12 | 60 | 0.665 |

### Per seed: verschil in Critical-dekking tegenover de basislijn

| Seed | basislijn | block (Δ) | mlp (Δ) | const (Δ) | ones (Δ) |
|---|---|---|---|---|---|
| 1 | 0.240 | +0.000 | +0.000 | -0.009 | -0.009 |
| 2 | 0.278 | +0.003 | +0.000 | +0.000 | -0.003 |
| 3 | 0.261 | -0.015 | -0.018 | -0.012 | -0.012 |
| 4 | 0.294 | +0.015 | +0.015 | +0.012 | +0.012 |
| 5 | 0.260 | -0.006 | -0.006 | -0.016 | -0.019 |
| 6 | 0.199 | +0.013 | +0.013 | +0.025 | +0.025 |
| 7 | 0.243 | +0.000 | +0.003 | +0.003 | +0.003 |
| 8 | 0.262 | -0.006 | -0.003 | -0.006 | -0.006 |
| 9 | 0.240 | -0.011 | -0.011 | -0.014 | -0.014 |
| 10 | 0.203 | +0.026 | +0.026 | +0.026 | +0.026 |
| gem. ± st.fout over seeds | | +0.002 ± 0.004 | +0.002 ± 0.004 | +0.001 ± 0.005 | +0.000 ± 0.005 |
