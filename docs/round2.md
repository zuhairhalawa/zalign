# Round 2: depth averaging (AUC change vs the official input)

Made by `experiments/score_round2.py`; plan in `experiments/PROTOCOL.md`.

| Method | PHerc. 0814 | PHerc. 0139 | PHerc. 1667 | All | Better | Worst |
| --- | --- | --- | --- | --- | --- | --- |
| zalign | +0.0042 | +0.0072 | -0.0052 | +0.0021 | 21/42 | -0.0335 |
| both | +0.0047 | +0.0073 | +0.0019 | +0.0046 | 29/42 | -0.0123 |
| D3o (control) | +0.0012 | +0.0061 | +0.0031 | +0.0035 | 33/42 | -0.0054 |
| D3z | +0.0084 | +0.0097 | -0.0033 | +0.0050 | 23/42 | -0.0281 |
| D6 | +0.0065 | +0.0112 | +0.0032 | +0.0070 | 31/42 | -0.0103 |
| Pick | +0.0035 | +0.0022 | -0.0055 | +0.0001 | 18/42 | -0.0429 |
