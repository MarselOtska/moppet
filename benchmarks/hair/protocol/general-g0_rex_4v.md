### rex_4v — `general-g0-*`

**Hair IoU** — a value in *italics* is a view the fit did not see.

| Subset | head-front | head-45-degr | head-profile | head-3quarte | head-back | seen mean | unseen mean | unseen worst |
|---|---|---|---|---|---|---|---|---|
| full | 0.836 | 0.838 | 0.855 | *0.757* | 0.910 | 0.860 | 0.757 | 0.757 (head-3quarte) |
| loo-03-01-head-front | *0.737* | 0.854 | 0.872 | *0.763* | 0.920 | 0.882 | 0.750 | 0.737 (head-front) |
| loo-03-02-head-45-degree | 0.838 | *0.717* | 0.869 | *0.776* | 0.918 | 0.875 | 0.747 | 0.717 (head-45-degr) |
| loo-03-03-head-profile | 0.848 | 0.850 | *0.445* | *0.492* | 0.895 | 0.864 | 0.468 | 0.445 (head-profile) |
| loo-03-05-head-back | 0.814 | 0.833 | 0.858 | *0.809* | *0.799* | 0.835 | 0.804 | 0.799 (head-back) |
| no-frontal | *0.619* | *0.595* | 0.879 | *0.787* | 0.924 | 0.902 | 0.667 | 0.595 (head-45-degr) |
| n1 | 0.864 | *0.638* | *0.511* | *0.678* | *0.684* | 0.864 | 0.627 | 0.511 (head-profile) |
| n2 | 0.824 | *0.751* | 0.872 | *0.808* | *0.776* | 0.848 | 0.778 | 0.751 (head-45-degr) |

**False hair on visible skin (%)** — a value in *italics* is a view the fit did not see.

| Subset | head-front | head-45-degr | head-profile | head-3quarte | head-back | seen mean | unseen mean | unseen worst |
|---|---|---|---|---|---|---|---|---|
| full | 0.9 | 1.1 | 2.0 | *13.1* | 5.5 | 2.4 | 13.1 | 13.1 (head-3quarte) |
| loo-03-01-head-front | *2.6* | 1.4 | 1.3 | *13.3* | 5.6 | 2.8 | 8.0 | 13.3 (head-3quarte) |
| loo-03-02-head-45-degree | 1.2 | *2.4* | 1.7 | *11.3* | 5.3 | 2.7 | 6.8 | 11.3 (head-3quarte) |
| loo-03-03-head-profile | 1.2 | 1.3 | *8.5* | *12.6* | 4.6 | 2.3 | 10.6 | 12.6 (head-3quarte) |
| loo-03-05-head-back | 1.2 | 1.6 | 2.1 | *13.7* | *24.7* | 1.7 | 19.2 | 24.7 (head-back) |
| no-frontal | *1.5* | *2.5* | 1.2 | *10.5* | 5.3 | 3.2 | 4.8 | 10.5 (head-3quarte) |
| n1 | 1.7 | *2.6* | *10.7* | *11.0* | *8.7* | 1.7 | 8.3 | 11.0 (head-3quarte) |
| n2 | 1.5 | *2.0* | 1.7 | *15.4* | *27.3* | 1.6 | 14.9 | 27.3 (head-back) |

**Predicted hair outside the reference hair (%)** — a value in *italics* is a view the fit did not see.

| Subset | head-front | head-45-degr | head-profile | head-3quarte | head-back | seen mean | unseen mean | unseen worst |
|---|---|---|---|---|---|---|---|---|
| full | 12.5 | 14.2 | 13.1 | *22.2* | 8.4 | 12.0 | 22.2 | 22.2 (head-3quarte) |
| loo-03-01-head-front | *21.4* | 13.5 | 11.1 | *21.6* | 7.4 | 10.7 | 21.5 | 21.6 (head-3quarte) |
| loo-03-02-head-45-degree | 13.4 | *26.5* | 11.8 | *20.1* | 7.6 | 10.9 | 23.3 | 26.5 (head-45-degr) |
| loo-03-03-head-profile | 12.6 | 13.4 | *55.0* | *50.2* | 9.8 | 11.9 | 52.6 | 55.0 (head-profile) |
| loo-03-05-head-back | 11.8 | 11.8 | 10.9 | *15.4* | *16.3* | 11.5 | 15.9 | 16.3 (head-back) |
| no-frontal | *35.2* | *38.8* | 10.2 | *19.4* | 6.8 | 8.5 | 31.1 | 38.8 (head-45-degr) |
| n1 | 10.9 | *35.6* | *47.5* | *27.6* | *31.0* | 10.9 | 35.4 | 47.5 (head-profile) |
| n2 | 11.3 | *22.6* | 9.9 | *17.1* | *20.7* | 10.6 | 20.1 | 22.6 (head-45-degr) |

In views the fit did not see: hair IoU 0.445–0.809; false hair on visible skin 1.5–27.3 %; predicted hair outside the reference hair 15.4–55.0 %.

**Leave-one-view-out hair IoU**

| View | seen by the full fit | left out | drop |
|---|---|---|---|
| head-front | 0.836 | 0.737 | 0.099 |
| head-45-degr | 0.838 | 0.717 | 0.121 |
| head-profile | 0.855 | 0.445 | 0.410 |
| head-back | 0.910 | 0.799 | 0.111 |

Mean left-out IoU 0.675, worst 0.445.
