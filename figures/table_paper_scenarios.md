| scenario | controller | H2 [mmol] | max. viol. [K] | violated steps | failed solves | solve time [s] | iterations |
|---|---|---|---|---|---|---|---|
| nominal | DeepONet MPC | 4.85 | 0 | 0 | 0 | 4.5 | 6.7 |
| nominal | NARX MPC fine | 4.93 | 0 | 0 | 0 | 229.1 | 8.7 |
| nominal | NARX MPC coarse | 4.94 | 0 | 0 | 0 | 89.9 | 8.4 |
| fault | DeepONet MPC | 3.64 | 0 | 0 | 0 | 5.4 | 9.3 |
| fault | NARX MPC fine | 3.59 | 0 | 0 | 63 | 161.4 | 5.1 |
| fault | NARX MPC coarse | 3.61 | 1.37 | 3 | 0 | 103.2 | 12 |
