import numpy as np
import torch

from claimcheck.rerank.features import N_FEATURES as N_RANK
from claimcheck.rerank.model import Reranker
from claimcheck.verify.torch_nli import N_FEATURES as N_JUDGE
from claimcheck.verify.torch_nli import NliNet


def weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_training_twice_gives_the_same_reranker():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(1, 1, (40, N_RANK)), rng.normal(0, 1, (40, N_RANK))
    runs = []
    for noise in (1, 2):
        torch.manual_seed(noise)  # whatever ran before must not matter
        m = Reranker()
        m.fit(pos, neg, epochs=3, verbose=False)
        runs.append(weights(m))
    assert torch.equal(*runs)


def test_training_twice_gives_the_same_judge():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, N_JUDGE)).astype(np.float32), rng.integers(0, 3, 60)
    runs = []
    for noise in (1, 2):
        torch.manual_seed(noise)
        m = NliNet()
        m.fit(X, y, epochs=3, verbose=False)
        runs.append(weights(m))
    assert torch.equal(*runs)
