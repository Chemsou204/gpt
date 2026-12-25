# makemore - Character-Level Name Generator

A from-scratch implementation of a neural network that learns to generate names character-by-character. This project follows Part 3 of Andrej Karpathy's [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) series.

## What This Project Does

Given a dataset of ~32,000 real names, this model learns the statistical and phonetic patterns of how characters follow one another. It then generates new, plausible names by sampling from the learned probability distribution.

**Example Output:**
```text
menitky
jamessira
ansieley
amili
nala
iswiley
casha
mad
casia
khriston

## Architecture:
Input (3 chars) → Embedding → Linear → BatchNorm → Tanh → Linear → Softmax → Next Char
     [3]           [10-dim]   [200]      [BN]    [Act]   [27]      [Prob]

Components:
Embedding Layer (C): Maps 27 characters (a-z + '.') to 10-dimensional dense vectors.
Hidden Layer (W1): Transforms the flattened 30-dimensional context into 200 neurons.
Batch Normalization: Stabilizes training by normalizing activations and applying learnable scale/shift parameters.
Output Layer (W2): Maps the 200 hidden features to 27 logits (one for each character in the vocabulary).

## Training Results:
| Step    | Train Loss | Test Loss |
|---------|------------|-----------|
| 0       | 3.30       | 3.30      |
| 25,000  | 2.53       | 2.25      |
| 50,000  | 2.09       | 2.19      |
| 75,000  | 2.40       | 2.18      |
| 100,000 | 2.16       | 2.18      |
| 125,000 | 2.15       | 2.18      |
| 150,000 | 2.19       | 2.17      |