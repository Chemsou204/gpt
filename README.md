# gpt
# Makemore - Character-Level Name Generator

A neural network that learns to generate realistic names by training on a dataset of real names. This project follows Andrej Karpathy's makemore tutorial series.

## Architecture

- **Input:** 3-character context window
- **Embedding Layer:** 10-dimensional embeddings for each character
- **Hidden Layer:** 200 neurons with tanh activation
- **Output Layer:** 27 logits (one per character in vocabulary)
- **Loss Function:** Cross-entropy

## Training Details

- **Batch Size:** 64
- **Iterations:** 200,000
- **Learning Rate Schedule:** 
  - 0.01 for first 100,000 steps
  - 0.001 for remaining 100,000 steps
- **Train/Test Split:** 80% training, 20% test

## How to Run

1. Install dependencies:
```bash
pip install torch