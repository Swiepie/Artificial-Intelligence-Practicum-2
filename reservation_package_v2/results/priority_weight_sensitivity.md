# Sensitivity to CSP priority weights

The same trained MLP and reservation weight (`rho = 1,000,000`) were compared
against the no-reservation CSP baseline. The evaluated weights are the original
`1000/100/10/1`, compressed `100/10/2/1`, requested `20/10/5/1`, and equal
`1/1/1/1` for Critical/High/Medium/Low. Each setting uses the same two
validation days for seed 42 and two days for each of seeds 1-10 (22 matched
seed-day units total).

| CSP weights | Policy | Critical covered | High covered | Medium covered | Low covered | Total assigned |
|---|---|---:|---:|---:|---:|---:|
| 1000/100/10/1 | Baseline | 315/1223 (25.8%) | 1324/2442 (54.2%) | 2968/3615 (82.1%) | 1518/1587 (95.7%) | 6125 |
| 1000/100/10/1 | MLP, rho 1e6 | 333/1223 (27.2%) | 1320/2442 (54.1%) | 2885/3615 (79.8%) | 1509/1587 (95.1%) | 6047 |
| 100/10/2/1 | Baseline | 316/1223 (25.8%) | 1323/2442 (54.2%) | 2968/3615 (82.1%) | 1519/1587 (95.7%) | 6126 |
| 100/10/2/1 | MLP, rho 1e6 | 333/1223 (27.2%) | 1320/2442 (54.1%) | 2885/3615 (79.8%) | 1509/1587 (95.1%) | 6047 |
| 20/10/5/1 | Baseline | 316/1223 (25.8%) | 1323/2442 (54.2%) | 2968/3615 (82.1%) | 1519/1587 (95.7%) | 6126 |
| 20/10/5/1 | MLP, rho 1e6 | 333/1223 (27.2%) | 1320/2442 (54.1%) | 2885/3615 (79.8%) | 1509/1587 (95.1%) | 6047 |
| 1/1/1/1 | Baseline | 316/1223 (25.8%) | 1323/2442 (54.2%) | 2968/3615 (82.1%) | 1519/1587 (95.7%) | 6126 |
| 1/1/1/1 | MLP, rho 1e6 | 333/1223 (27.2%) | 1320/2442 (54.1%) | 2885/3615 (79.8%) | 1509/1587 (95.1%) | 6047 |

With this high, fixed reservation penalty, changing the CSP priority weights
barely changed the assignments: the MLP produced the same counts in all four
settings, while the baseline changed by at most one assignment. This suggests the
reservation cost dominates the tested priority-weight differences in these
runs. It is not evidence that priority weights never matter; the comparison
covers only 22 seed-day units and one fixed rho.

Detailed runs:

- Original weights: `results/reservation_experiment/report.md`
- `100/10/2/1`: `results/priority_weights_100_10_2_1/report.md`
- `20/10/5/1`: `results/priority_weights_20_10_5_1/report.md`
- `1/1/1/1`: `results/priority_weights_equal_1/report.md`
