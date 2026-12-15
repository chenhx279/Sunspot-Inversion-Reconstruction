**Table 4 — Loss decomposition: what the objective can and cannot reach**

| Quantity | Value | Meaning |
|---|---|---|
| total steps | 21000 | stage 1 + 2 + 3 |
| final velocity MSE | 1.242 | training objective |
| predict-v=0 baseline | 1.712 | no learning at all |
| variance removed | 27.5% | fraction of the error the model cancels |
| $t\in[0,0.2)$ | 1.394 / 1.714 | model / predict-v=0 |
| $t\in[0.2,0.4)$ | 1.348 / 1.709 | model / predict-v=0 |
| $t\in[0.4,0.6)$ | 1.254 / 1.711 | model / predict-v=0 |
| $t\in[0.6,0.8)$ | 1.137 / 1.712 | model / predict-v=0 |
| $t\in[0.8,1.0]$ | 1.078 / 1.715 | model / predict-v=0 |
