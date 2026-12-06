# Vraagclassificator: resultaten

Label: minstens één High/Critical-incident met skill g in de volgende 900 s. Backend: torch. Seed 42, init-seed 0.
Rijen: fit 57600, dev 11520, validatie 17280. Gekozen model (laagste dev log-loss): `mlp_16`.

| Model | dev log-loss | dev Brier | dev AUC | val log-loss | val Brier | val AUC |
|---|---|---|---|---|---|---|
| constant | 0.5589 | 0.1886 | 0.500 | 0.5555 | 0.1874 | 0.500 |
| blokgemiddelde | 0.4820 | 0.1579 | 0.738 | 0.4730 | 0.1545 | 0.744 |
| logistisch | 0.4814 | 0.1577 | 0.739 | 0.4731 | 0.1545 | 0.746 |
| mlp_16 | 0.4811 | 0.1576 | 0.739 | 0.4720 | 0.1542 | 0.747 |
| mlp_32 | 0.4815 | 0.1577 | 0.739 | 0.4724 | 0.1543 | 0.746 |
| mlp_64 | 0.4819 | 0.1579 | 0.739 | 0.4725 | 0.1544 | 0.747 |

## Per skill (validatie, model `mlp_16`)

| Skill | basiskans | gem. voorspeld | AUC blokgem. | AUC logistisch | AUC MLP |
|---|---|---|---|---|---|
| CPR | 0.198 | 0.201 | 0.740 | 0.745 | 0.740 |
| Evacuation | 0.426 | 0.415 | 0.708 | 0.714 | 0.712 |
| Fire suppression | 0.269 | 0.259 | 0.764 | 0.767 | 0.772 |
| First aid | 0.445 | 0.448 | 0.650 | 0.649 | 0.653 |
| Law enforcement | 0.103 | 0.111 | 0.718 | 0.735 | 0.730 |
| Life support | 0.096 | 0.108 | 0.767 | 0.760 | 0.763 |
| Medical emergency | 0.480 | 0.454 | 0.771 | 0.768 | 0.768 |
| Pumping operations | 0.205 | 0.214 | 0.766 | 0.765 | 0.767 |
| Rescue | 0.632 | 0.634 | 0.773 | 0.776 | 0.773 |
| Security | 0.225 | 0.224 | 0.770 | 0.774 | 0.775 |
| Traffic control | 0.312 | 0.319 | 0.754 | 0.752 | 0.764 |

## Trainingsverloop (epochs tot stoppen)

- logistisch: 29 epochs, laatste dev-verlies 0.4816, beste 0.4814
- mlp_16: 24 epochs, laatste dev-verlies 0.4812, beste 0.4811
- mlp_32: 21 epochs, laatste dev-verlies 0.4816, beste 0.4815
- mlp_64: 28 epochs, laatste dev-verlies 0.4821, beste 0.4819
