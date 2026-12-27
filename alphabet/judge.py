import torch
from torch import nn
import torch.nn.functional as F

from .data import derive, generator
from .models import amp, initialize


class Reader(nn.Module):
    def __init__(self, cnn):
        super().__init__()
        if cnn:
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Flatten(),
                nn.Linear(64 * 49, 128), nn.ReLU())
        else:
            self.features = nn.Sequential(nn.Flatten(), nn.Linear(784, 512),
                                          nn.ReLU(), nn.Linear(512, 128), nn.ReLU())
        self.head = nn.Linear(128, 26)

    def forward(self, x):
        h = self.features(x[:, None].float() / 255)
        return self.head(h).float(), h.float()


def train_readers(x, y, steps=2000, batch=512):
    readers = []
    for kind in ("cnn", "mlp"):
        seed = derive("reader", 0, 0, kind)
        rng = generator(x.device, seed)
        net = initialize(lambda: Reader(kind == "cnn"), seed, x.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, fused=x.is_cuda)
        for _ in range(steps):
            i = torch.randint(len(x), (batch,), generator=rng, device=x.device)
            opt.zero_grad(set_to_none=True)
            with amp(x.device):
                loss = F.cross_entropy(net(x[i])[0], y[i].long())
            loss.backward()
            opt.step()
        readers.append(net.eval())
    return readers
