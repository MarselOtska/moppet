### vela_4v — `general-g0-*`

**Hair IoU** — a value in *italics* is a view the fit did not see.

| Subset | front-head | 45-degree-he | profile-head | 3-quartes-ba | back-head | seen mean | unseen mean | unseen worst |
|---|---|---|---|---|---|---|---|---|
| full | 0.808 | 0.775 | 0.891 | *0.779* | 0.751 | 0.806 | 0.779 | 0.779 (3-quartes-ba) |
| loo-03-01-front-head | *0.549* | 0.818 | 0.907 | *0.705* | 0.774 | 0.833 | 0.627 | 0.549 (front-head) |
| loo-03-02-45-degree-head | 0.837 | *0.473* | 0.900 | *0.780* | 0.881 | 0.873 | 0.627 | 0.473 (45-degree-he) |
| loo-03-03-profile-head | 0.839 | 0.774 | *0.665* | *0.708* | 0.775 | 0.796 | 0.687 | 0.665 (profile-head) |
| loo-03-05-back-head | 0.856 | 0.880 | 0.891 | *0.762* | *0.643* | 0.876 | 0.702 | 0.643 (back-head) |
| no-frontal | *0.532* | *0.454* | 0.916 | *0.812* | 0.936 | 0.926 | 0.599 | 0.454 (45-degree-he) |
| n1 | 0.888 | *0.560* | *0.525* | *0.631* | *0.615* | 0.888 | 0.583 | 0.525 (profile-head) |
| n2 | 0.870 | *0.697* | 0.911 | *0.742* | *0.672* | 0.890 | 0.704 | 0.672 (back-head) |

**False hair on visible skin (%)** — a value in *italics* is a view the fit did not see.

| Subset | front-head | 45-degree-he | profile-head | 3-quartes-ba | back-head | seen mean | unseen mean | unseen worst |
|---|---|---|---|---|---|---|---|---|
| full | 2.8 | 3.7 | 4.3 | *70.0* | 0.8 | 2.9 | 70.0 | 70.0 (3-quartes-ba) |
| loo-03-01-front-head | *7.6* | 4.2 | 5.5 | *75.0* | 1.5 | 3.7 | 41.3 | 75.0 (3-quartes-ba) |
| loo-03-02-45-degree-head | 3.2 | *6.2* | 6.8 | *69.6* | 1.5 | 3.8 | 37.9 | 69.6 (3-quartes-ba) |
| loo-03-03-profile-head | 2.6 | 4.1 | *20.6* | *94.5* | 0.9 | 2.5 | 57.5 | 94.5 (3-quartes-ba) |
| loo-03-05-back-head | 2.9 | 3.6 | 4.5 | *76.3* | *11.1* | 3.7 | 43.7 | 76.3 (3-quartes-ba) |
| no-frontal | *19.3* | *11.8* | 5.7 | *57.8* | 2.0 | 3.8 | 29.6 | 57.8 (3-quartes-ba) |
| n1 | 3.9 | *27.2* | *72.0* | *86.2* | *13.2* | 3.9 | 49.6 | 86.2 (3-quartes-ba) |
| n2 | 3.3 | *5.8* | 5.9 | *71.0* | *4.2* | 4.6 | 27.0 | 71.0 (3-quartes-ba) |

**Predicted hair outside the reference hair (%)** — a value in *italics* is a view the fit did not see.

| Subset | front-head | 45-degree-he | profile-head | 3-quartes-ba | back-head | seen mean | unseen mean | unseen worst |
|---|---|---|---|---|---|---|---|---|
| full | 8.9 | 7.0 | 4.6 | *21.0* | 24.7 | 11.3 | 21.0 | 21.0 (3-quartes-ba) |
| loo-03-01-front-head | *38.0* | 7.9 | 6.1 | *29.1* | 22.1 | 12.0 | 33.5 | 38.0 (front-head) |
| loo-03-02-45-degree-head | 6.2 | *33.7* | 7.1 | *21.3* | 11.3 | 8.2 | 27.5 | 33.7 (45-degree-he) |
| loo-03-03-profile-head | 6.4 | 7.3 | *32.1* | *27.9* | 22.4 | 12.0 | 30.0 | 32.1 (profile-head) |
| loo-03-05-back-head | 9.3 | 6.2 | 6.2 | *23.0* | *35.7* | 7.2 | 29.3 | 35.7 (back-head) |
| no-frontal | *28.5* | *32.8* | 6.4 | *17.9* | 4.9 | 5.7 | 26.4 | 32.8 (45-degree-he) |
| n1 | 7.2 | *40.1* | *44.9* | *35.6* | *38.4* | 7.2 | 39.8 | 44.9 (profile-head) |
| n2 | 7.2 | *20.4* | 5.7 | *25.1* | *32.7* | 6.4 | 26.1 | 32.7 (back-head) |

In views the fit did not see: hair IoU 0.454–0.812; false hair on visible skin 4.2–94.5 %; predicted hair outside the reference hair 17.9–44.9 %.

**Leave-one-view-out hair IoU**

| View | seen by the full fit | left out | drop |
|---|---|---|---|
| front-head | 0.808 | 0.549 | 0.259 |
| 45-degree-he | 0.775 | 0.473 | 0.302 |
| profile-head | 0.891 | 0.665 | 0.226 |
| back-head | 0.751 | 0.643 | 0.109 |

Mean left-out IoU 0.583, worst 0.473.
