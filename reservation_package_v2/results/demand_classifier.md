# Vraagclassificator: resultaten

Label: minstens één High/Critical-incident met skill g in de volgende 900 s. Backend: numpy. Seed 42, init-seed 0.
Rijen: fit 57600, dev 11520, validatie 17280. Gekozen model (laagste dev log-loss): `mlp_16`.

| Model | dev log-loss | dev Brier | dev AUC | val log-loss | val Brier | val AUC |
|---|---|---|---|---|---|---|
| constant | 0.5589 | 0.1886 | 0.500 | 0.5555 | 0.1874 | 0.500 |
| blokgemiddelde | 0.4820 | 0.1579 | 0.738 | 0.4730 | 0.1545 | 0.744 |
| logistisch | 0.4816 | 0.1577 | 0.740 | 0.4733 | 0.1546 | 0.746 |
| mlp_16 | 0.4821 | 0.1578 | 0.738 | 0.4726 | 0.1543 | 0.747 |
| mlp_32 | 0.4833 | 0.1584 | 0.736 | 0.4741 | 0.1550 | 0.745 |
| mlp_64 | 0.4830 | 0.1582 | 0.739 | 0.4755 | 0.1555 | 0.744 |

## Per skill (validatie, model `mlp_16`)

| Skill | basiskans | gem. voorspeld | AUC blokgem. | AUC logistisch | AUC MLP |
|---|---|---|---|---|---|
| CPR | 0.198 | 0.202 | 0.740 | 0.744 | 0.742 |
| Evacuation | 0.426 | 0.413 | 0.708 | 0.714 | 0.722 |
| Fire suppression | 0.269 | 0.260 | 0.764 | 0.767 | 0.768 |
| First aid | 0.445 | 0.445 | 0.650 | 0.648 | 0.651 |
| Law enforcement | 0.103 | 0.110 | 0.718 | 0.733 | 0.730 |
| Life support | 0.096 | 0.106 | 0.767 | 0.764 | 0.767 |
| Medical emergency | 0.480 | 0.456 | 0.771 | 0.768 | 0.765 |
| Pumping operations | 0.205 | 0.212 | 0.766 | 0.765 | 0.768 |
| Rescue | 0.632 | 0.634 | 0.773 | 0.776 | 0.776 |
| Security | 0.225 | 0.225 | 0.770 | 0.773 | 0.773 |
| Traffic control | 0.312 | 0.319 | 0.754 | 0.751 | 0.753 |

## Trainingsverloop (epochs tot stoppen)

- logistisch: 32 epochs, laatste dev-verlies 0.4817, beste 0.4816
- mlp_16: 64 epochs, laatste dev-verlies 0.4822, beste 0.4821
- mlp_32: 43 epochs, laatste dev-verlies 0.4833, beste 0.4833
- mlp_64: 46 epochs, laatste dev-verlies 0.4832, beste 0.4830
