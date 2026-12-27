# Can an AI forget its own alphabet?

I trained a small model to draw handwritten letters. Then I trained a new model only on the drawings of the first one, a third model on the drawings of the second one, and so on for 20 generations. I wanted to see which letters disappear first.

The answer depends on the type of model. One type forgets the alphabet. The other stays about as readable as before, but loses most of the variety of real handwriting.

![The alphabet of the flow model from generation 0 to generation 20](figures/headline.png)

## Try it

[Open the demo](https://qileon.github.io/can-an-ai-forget-its-own-alphabet/), write a word and move the slider through the generations. It also works offline: open `docs/index.html` in a browser.

## How it works

1. Generation 0 learns from 26,000 real letters from EMNIST, 1,000 for each letter of the alphabet.
2. It draws 26,000 new letters.
3. The next generation starts from zero and learns only from those drawings. In some runs, 1%, 5% or 10% of the training set is a fixed group of real letters.

I measure two things in every generation, with a separate network that was trained on real letters only:

- **Read:** how often it names the right letter. It gets 93% of real letters right.
- **Variety:** how much the drawings of one letter differ from each other. The reading network turns every image into 128 numbers before it names a letter. For each letter I take the standard deviation of these numbers over 200 drawings, average it, and divide it by the same value for real letters. 100% means as much variety as real handwriting.

I used two types of model. A **flow** model starts from noise and turns it into a letter in small steps. This is the idea behind many image generators. A **VAE** squeezes each image into a few numbers and learns to draw it back.

| | Flow | VAE |
| --- | --- | --- |
| Method | Conditional flow matching with straight paths | Conditional VAE |
| Network | Small U-Net | Fully connected layers, 16 latent numbers |
| Parameters | 855,236 | 2,106,416 |
| Drawing | 9 Heun steps | One pass |
| Training per generation | AdamW, learning rate 0.002, 2,000 steps with 512 images (about 39 epochs) | The same |

Both get the letter as an input, and all images are 28x28 pixels.

## What I found

![Read share over the generations for both models](figures/decay.png)

| Model | Read, generation 0 | Read, generation 20 | Variety, generation 0 | Variety, generation 20 |
| --- | --- | --- | --- | --- |
| Flow | 79.2 ± 0.3% | **20.0 ± 1.5%** | 100.2 ± 0.4% | 77.3 ± 0.3% |
| VAE | 82.2 ± 0.9% | 83.1 ± 5.3% | 87.3 ± 2.0% | **38.4 ± 0.6%** |

These are the mean and standard deviation of three runs.

**The flow model forgets.** The lines get gaps, and after 20 generations the letters are groups of dots.

**The VAE forgets the handwriting.** On average its letters stay as readable as before, but the drawings of one letter become more and more alike:

![The alphabet of the VAE from generation 0 to generation 20](figures/headline_vae.png)

![Variety inside each letter over the generations](figures/spread.png)

If I had only checked whether the letters can be read, the VAE would look healthy. I also measured variety directly on the pixels, without any network, and it falls there too (from 77% to 19% of the real variance).

### Which letters go first

![Read share of every letter over the generations](figures/letters.png)

I call a letter lost when it is read less than half as often as real examples of that letter. In the flow model D and G are lost after one generation, A and Q after one or two. M, W and I are never lost in 20 generations.

The order is not random. If I rank the letters by how often they are read over generations 1 to 20, three runs with different random seeds give almost the same list (rank correlation 0.96 to 0.98). A part of this is simple: letters that generation 0 already draws badly also stay low later (0.74). My guess for the rest is that a few broken lines can still pass for an M, a W or an I, but not for a D. I did not test that.

### Does some real data help?

| Real letters in training | Flow, read | Flow, variety | VAE, read | VAE, variety |
| --- | --- | --- | --- | --- |
| 0% | 20 ± 2% | 77 ± 0.3% | 83 ± 5% | 38 ± 1% |
| 1% | 21% | 80% | 81 ± 9% | 46 ± 4% |
| 5% | 30% | 88% | 76 ± 4% | 62 ± 4% |
| 10% | 42% | 94% | 73 ± 2% | 71 ± 1% |

All numbers are from generation 20. Those with ± are the mean and standard deviation of three runs, the others are one run. 1% does almost nothing for the flow model. 5% and 10% slow the loss down, but even with 10% the letters are far from the 79% of generation 0.

For the VAE, real letters keep the variety and make the drawings a little harder to read. One possible reason is that more varied letters are harder for the reading network. I did not test this.

### Is it only my settings?

The flow model draws in 9 steps and trains for 2,000 steps, which is not much. I repeated the first five generations with three times more drawing steps, and again with twice as much training:

| Setting | Read, generation 0 | Read, generation 5 |
| --- | --- | --- |
| Normal, same random seed | 79% | 47% |
| 27 drawing steps | 79% | 45% |
| 4,000 training steps | 82% | 56% |

Each row is one run. The mean of the three normal runs at generation 5 is 47.7 ± 1.3%.

Going from 9 to 27 drawing steps did not help. Longer training makes the first generation better and the loss slower, but the letters still go. So the speed depends on my settings, and a better model would probably need more generations to get this bad. I did not find a setting that stops it, but I only tried these two.

## What is new here and what is not

| Finding | Source |
| --- | --- |
| Models that train on their own output get worse | Known as model collapse, [Shumailov et al.](https://arxiv.org/abs/2305.17493) |
| Fresh real data in every generation is needed to keep quality and diversity | Known, [Alemohammad et al.](https://arxiv.org/abs/2307.01850) |
| The per-letter order, and the two different ways to fail on the same alphabet | My tests. I did not find them in a short search, but I did not do a full literature review |

## Limits

- Small models and 28x28 images. This says little about how fast a large model would fail.
- The flow model was run with 3 seeds at 0%, and with 1 seed at 1%, 5% and 10%. Every VAE setting has 3 seeds.
- The control runs in the last table have 1 seed.
- The real letters are the same fixed group in every generation. New real letters each time could help more.
- Read is the opinion of a network. A second network of another type gives nearly the same numbers (20% for the flow model at generation 20).
- EMNIST mixes capital and small letters. After 20 generations some VAE letters are a shape between the two. I tried to measure which form survives, but the network I trained for that was not reliable on such shapes, so I left it out.

## Run it

```bash
pip install -r requirements.txt
python prepare_data.py            # downloads about 60 MB into ../data
python -m unittest discover tests # checks on the parts that could fake the result
python run_all.py                 # all chains, continues where it stopped
python pixel_check.py             # variety without a network
python figures.py                 # figures and docs/results.md
python export_demo.py             # drawings for the browser demo
```

The numbers are already in `results/`. The drawings and checkpoints are not, because they are large, so `pixel_check.py`, `export_demo.py` and some of the figures need your own run first. The two control runs are `run_all.py --families flow --shares 0 --seeds 0 --generations 5` with `--sampling-steps 27 --root results/check_draw` or `--steps 4000 --root results/check_train`. The main tables are in [docs/results.md](docs/results.md), and the measurements of every generation are in `results/`. The `time_of_loss` field in those files uses a fixed limit of 50%, not the rule I use in this text.

## Files

```text
alphabet/models.py    the flow model and the VAE
alphabet/chain.py     one chain of generations
alphabet/judge.py     the networks that read the letters
alphabet/metrics.py   read, variety and the rest
docs/                 browser demo and results table
```

## Data and license

The code is under the MIT license. EMNIST is by G. Cohen, S. Afshar, J. Tapson and A. van Schaik.
