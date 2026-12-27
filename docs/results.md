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
| Flow | 0% | 2 | 0..20 | 79.0% | 19.2% | 0.78 | 23 / 26 |
| Flow | 1% | 1 | 0..20 | 79.0% | 20.7% | 0.80 | 23 / 26 |
| Flow | 10% | 1 | 0..20 | 79.0% | 41.9% | 0.94 | 19 / 26 |
| VAE | 0% | 3 | 0..20 | 82.2% | 83.1% | 0.38 | 2 / 26 |
| VAE | 1% | 3 | 0..20 | 82.2% | 81.2% | 0.46 | 3 / 26 |
| VAE | 5% | 3 | 0..20 | 82.2% | 76.3% | 0.62 | 3 / 26 |
| VAE | 10% | 3 | 0..20 | 82.2% | 73.3% | 0.71 | 3 / 26 |

## Do both models lose the same letters? (0% real letters)

| Comparison | Spearman rho | Permutation p |
| --- | --- | --- |
| Flow vs VAE | 0.522 | 0.0060 |

## Per-letter breakdown: Flow (0% real letters, 2 seeds)

| Letter | Gen 0 read | Final read | Time of loss | Final top answer |
| --- | --- | --- | --- | --- |
| A | 55.8% | 10.0% | 2 | N (12%) |
| B | 79.7% | 4.8% | 4 | E (11%) |
| C | 89.7% | 14.5% | 10 | C (14%) |
| D | 64.2% | 0.5% | 1 | J (12%) |
| E | 84.3% | 25.2% | 11 | E (25%) |
| F | 79.8% | 19.0% | 9 | F (19%) |
| G | 52.8% | 4.0% | 1 | E (10%) |
| H | 79.0% | 18.0% | 5 | H (18%) |
| I | 73.0% | 46.8% | never | I (47%) |
| J | 84.5% | 22.7% | 7 | J (23%) |
| K | 91.0% | 16.5% | 8 | K (16%) |
| L | 60.0% | 3.8% | 3 | I (31%) |
| M | 90.7% | 57.7% | never | M (58%) |
| N | 77.8% | 24.8% | 5 | N (25%) |
| O | 92.8% | 9.0% | 8 | U (14%) |
| P | 81.2% | 10.8% | 3 | R (20%) |
| Q | 62.3% | 2.0% | 1 | W (8%) |
| R | 69.5% | 15.0% | 5 | R (15%) |
| S | 93.3% | 23.0% | 8 | S (23%) |
| T | 78.5% | 15.0% | 4 | T (15%) |
| U | 82.2% | 20.8% | 5 | W (28%) |
| V | 83.0% | 8.5% | 6 | N (20%) |
| W | 93.3% | 60.0% | never | W (60%) |
| X | 84.3% | 17.0% | 8 | X (17%) |
| Y | 81.2% | 20.5% | 9 | Y (20%) |
| Z | 90.5% | 28.5% | 10 | Z (28%) |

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
