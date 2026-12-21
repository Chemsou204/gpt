import torch
import torch.nn.functional as F

words = open('names.txt').read().splitlines()

chars = sorted(list(set(''.join(words))))
stoi = {s: i+1 for i, s in enumerate(chars)}
stoi['.'] = 0
itos = {i: s for s, i in stoi.items()}
vocab_size = len(stoi)

block_size = 3
X, Y = [], []

for w in words:
    context = [0] * block_size
    for ch in w + '.':
        ix = stoi[ch]
        X.append(context)
        Y.append(ix)
        context = context[1:] + [ix]

X = torch.tensor(X)
Y = torch.tensor(Y)

n = len(X)
n_train = int(0.8 * n)

perm = torch.randperm(n)
X = X[perm]
Y = Y[perm]

X_train, Y_train = X[:n_train], Y[:n_train]
X_test, Y_test = X[n_train:], Y[n_train:]

print(f"Training examples: {len(X_train)}")
print(f"Test examples: {len(X_test)}")

C = torch.randn((vocab_size, 10), requires_grad=True)
W1 = torch.randn((block_size * 10, 200), requires_grad=True)
b1 = torch.randn(200, requires_grad=True)
W2 = torch.randn((200, vocab_size), requires_grad=True)
b2 = torch.randn(vocab_size, requires_grad=True)

parameters = [C, W1, b1, W2, b2]

for i in range(200000):

    if i < 100000:
        lr = 0.01
    else:
        lr = 0.001

    ix = torch.randint(0, X_train.shape[0], (64,))
    Xb, Yb = X_train[ix], Y_train[ix]

    emb = C[Xb]
    x_flat = emb.view(-1, 30)
    h1 = torch.tanh(x_flat @ W1 + b1)
    logits = h1 @ W2 + b2
    loss = F.cross_entropy(logits, Yb)

    for p in parameters:
        p.grad = None
    loss.backward()

    for p in parameters:
        p.data -= lr * p.grad

    if i % 25000 == 0:
        with torch.no_grad():
            emb_test = C[X_test]
            x_flat_test = emb_test.view(-1, 30)
            h1_test = torch.tanh(x_flat_test @ W1 + b1)
            logits_test = h1_test @ W2 + b2
            test_loss = F.cross_entropy(logits_test, Y_test)
        
        print(f"Step {i}, Train Loss: {loss.item():.4f}, Test Loss: {test_loss.item():.4f}")