# Results summary

## Reader baseline on real letters

| Metric | Mean across 26 letters |
| --- | --- |
| Primary reader (CNN) read share | 93.2% |
| Secondary reader (MLP) read share | 90.9% |
| Primary reader mean confidence | 91.4% |

## Summary by model family and real share

| Family | Real share | Seeds | Common gens | Gen 0 read | Final read | Final spread | Lost letters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Flow | 0% | 3 | 0..20 | 79.2% | 20.0% | 0.77 | 23 / 26 |
| Flow | 1% | 1 | 0..20 | 79.0% | 20.7% | 0.80 | 23 / 26 |
| Flow | 5% | 1 | 0..20 | 79.0% | 30.2% | 0.88 | 23 / 26 |
| Flow | 10% | 1 | 0..20 | 79.0% | 41.9% | 0.94 | 19 / 26 |
| VAE | 0% | 3 | 0..20 | 82.2% | 83.1% | 0.38 | 2 / 26 |
| VAE | 1% | 3 | 0..20 | 82.2% | 81.2% | 0.46 | 3 / 26 |
| VAE | 5% | 3 | 0..20 | 82.2% | 76.3% | 0.62 | 3 / 26 |
| VAE | 10% | 3 | 0..20 | 82.2% | 73.3% | 0.71 | 3 / 26 |

## Do both models lose the same letters? (0% real letters)

| Comparison | Spearman rho | Permutation p |
| --- | --- | --- |
| Flow vs VAE | 0.517 | 0.0066 |

## Per-letter breakdown: Flow (0% real letters, 3 seeds)

| Letter | Gen 0 read | Final read | Time of loss | Final top answer |
| --- | --- | --- | --- | --- |
| A | 56.0% | 8.7% | 1 | N (12%) |
| B | 80.7% | 4.7% | 4 | Z (10%) |
| C | 89.3% | 20.2% | 10 | C (20%) |
| D | 64.0% | 1.2% | 1 | J (12%) |
| E | 86.5% | 26.3% | 11 | E (26%) |
| F | 80.2% | 21.3% | 8 | F (21%) |
| G | 53.2% | 4.5% | 1 | E (9%) |
| H | 79.5% | 16.8% | 5 | H (17%) |
| I | 74.3% | 53.5% | never | I (54%) |
| J | 83.3% | 26.8% | 8 | J (27%) |
| K | 90.3% | 14.5% | 8 | K (14%) |
| L | 60.3% | 5.7% | 3 | I (38%) |
| M | 91.8% | 58.2% | never | M (58%) |
| N | 78.8% | 25.3% | 5 | N (25%) |
| O | 91.7% | 7.2% | 8 | U (12%) |
| P | 83.2% | 9.8% | 3 | R (21%) |
| Q | 61.5% | 2.8% | 1 | W (9%) |
| R | 70.2% | 16.3% | 4 | R (16%) |
| S | 94.3% | 22.5% | 8 | S (22%) |
| T | 78.3% | 13.8% | 4 | T (14%) |
| U | 81.0% | 19.8% | 6 | W (25%) |
| V | 83.0% | 9.8% | 4 | N (19%) |
| W | 92.3% | 62.5% | never | W (62%) |
| X | 84.5% | 17.2% | 8 | X (17%) |
| Y | 81.3% | 19.8% | 8 | Y (20%) |
| Z | 89.3% | 31.2% | 10 | Z (31%) |

## Per-letter breakdown: VAE (0% real letters, 3 seeds)

| Letter | Gen 0 read | Final read | Time of loss | Final top answer |
| --- | --- | --- | --- | --- |
| A | 72.8% | 57.0% | never | A (57%) |
| B | 79.7% | 74.8% | never | B (75%) |
| C | 94.8% | 99.2% | never | C (99%) |
| D | 59.5% | 43.5% | 4 | D (44%) |
| E | 88.5% | 92.7% | never | E (93%) |
| F | 83.8% | 69.5% | never | F (70%) |
| G | 63.3% | 86.0% | never | G (86%) |
| H | 80.2% | 84.8% | never | H (85%) |
| I | 75.5% | 78.2% | never | I (78%) |
| J | 85.8% | 97.5% | never | J (98%) |
| K | 94.7% | 100.0% | never | K (100%) |
| L | 41.8% | 50.8% | 3 | L (51%) |
| M | 93.8% | 98.8% | never | M (99%) |
| N | 92.0% | 93.2% | never | N (93%) |
| O | 90.0% | 59.3% | never | O (59%) |
| P | 86.0% | 61.7% | never | P (62%) |
| Q | 61.7% | 58.0% | never | Q (58%) |
| R | 86.8% | 90.7% | never | R (91%) |
| S | 96.2% | 99.7% | never | S (100%) |
| T | 80.3% | 80.5% | never | T (80%) |
| U | 92.2% | 99.8% | never | U (100%) |
| V | 78.7% | 96.2% | never | V (96%) |
| W | 93.2% | 98.0% | never | W (98%) |
| X | 90.2% | 99.0% | never | X (99%) |
| Y | 84.8% | 96.3% | never | Y (96%) |
| Z | 90.7% | 96.2% | never | Z (96%) |
