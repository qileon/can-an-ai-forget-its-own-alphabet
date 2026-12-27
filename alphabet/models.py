import copy
import math

import torch
from torch import nn
import torch.nn.functional as F

from .data import generator


def amp(device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def initialize(factory, seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return factory().to(device=device, memory_format=torch.channels_last)


class Model:
    def __init__(self, batch=512, sampling_steps=9):
        self.batch = batch
        self.sampling_steps = sampling_steps

    def fit(self, x, y, steps, seed):
        rng = generator(x.device, seed)
        net = initialize(self.network, seed, x.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, fused=x.is_cuda)
        self.net = copy.deepcopy(net).requires_grad_(False) if self.ema else net
        warmup = min(100, steps // 10)
        for step in range(steps):
            progress = max(0, step - warmup) / (steps - warmup)
            scale = min(1, (step + 1) / max(1, warmup))
            decay = .55 + .45 * math.cos(math.pi * progress)
            opt.param_groups[0]["lr"] = self.lr * scale * decay
            i = torch.randint(len(x), (self.batch,), device=x.device, generator=rng)
            opt.zero_grad(set_to_none=True)
            with amp(x.device):
                loss = self.loss(net, x[i, None].float() / 255, y[i].long(), rng)
            loss.backward()
            opt.step()
            if self.ema:
                weight = max(0.01, 2 / (step + 2))
                torch._foreach_lerp_(list(self.net.parameters()),
                                     [p.detach() for p in net.parameters()], weight)
        self.net.eval()

    @torch.inference_mode()
    def sample(self, y, seed):
        rng = generator(y.device, seed)
        with amp(y.device):
            return torch.cat([(self.draw(b.long(), rng)[:, 0].float().clamp(0, 1)
                               * 255).round().byte() for b in y.split(self.batch)])


class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.GroupNorm(8, channels)
        self.cond = nn.Linear(128, 2 * channels)
        self.refine = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x, emb):
        scale, shift = self.cond(emb)[:, :, None, None].chunk(2, 1)
        h = self.norm(self.conv(x))
        return x + self.refine(F.silu(h * (1 + scale) + shift))


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", math.pi * 2 ** torch.linspace(0, 5, 32))
        self.time = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.cls = nn.Embedding(26, 128)
        self.start = nn.Conv2d(4, 32, 3, padding=1)
        self.down = nn.Conv2d(32, 96, 4, 2, 1)
        self.mid = nn.ModuleList(Block(96) for _ in range(3))
        self.up = nn.Conv2d(96, 128, 3, padding=1)
        self.end = Block(64)
        self.out = nn.Conv2d(64, 4, 3, padding=1)

    def forward(self, x, t, y):
        phase = t[:, None] * self.freq
        e = self.cls(y) + self.time(torch.cat((phase.sin(), phase.cos()), 1))
        a = F.silu(self.start(F.pixel_unshuffle(x, 2)))
        h = self.down(a)
        for block in self.mid:
            h = block(h, e)
        h = self.end(torch.cat((a, F.pixel_shuffle(self.up(h), 2)), 1), e)
        return F.pixel_shuffle(self.out(h), 2)


class FlowModel(Model):
    lr = .002
    network = UNet
    ema = True

    def loss(self, net, x, y, rng):
        z = torch.randn(x.shape, device=x.device, generator=rng)
        t = (torch.randn(len(y), device=x.device, generator=rng) - .6).sigmoid()
        v = 2 * x - 1 - z
        return F.mse_loss(net(z + t[:, None, None, None] * v, t, y), v)

    def draw(self, y, rng):
        x = torch.randn((len(y), 1, 28, 28), device=y.device, generator=rng)
        dt = 1 / self.sampling_steps
        for i in range(self.sampling_steps):
            t = torch.full((len(y),), i / self.sampling_steps, device=y.device)
            v = self.net(x, t, y).float()
            if i + 1 < self.sampling_steps:
                v = (v + self.net(x + dt * v, t + dt, y)) / 2
            x.add_(v, alpha=dt)
        return (x + 1) / 2


class VAE(nn.Module):
    latent = 16

    def __init__(self):
        super().__init__()
        self.cls = nn.Embedding(26, 128)
        self.encoder = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 512), nn.SiLU(),
            nn.Linear(512, 256), nn.SiLU())
        self.stats = nn.Sequential(nn.Linear(384, 256), nn.SiLU(),
                                   nn.Linear(256, 2 * self.latent))
        self.start = nn.Linear(self.latent, 512)
        self.layers = nn.ModuleList(nn.Linear(512, 512) for _ in range(3))
        self.cond = nn.Linear(128, 4 * 512)
        self.out = nn.Linear(512, 784)

    def decode(self, z, y):
        first, *biases = self.cond(self.cls(y)).chunk(4, 1)
        h = F.silu(self.start(z) + first)
        for layer, bias in zip(self.layers, biases):
            h = F.silu(layer(h) + bias)
        return self.out(h).view(-1, 1, 28, 28)


class VAEModel(Model):
    lr = .002
    network = VAE
    ema = False

    def loss(self, net, x, y, rng):
        h = torch.cat((net.encoder(x), net.cls(y)), 1)
        mu, logvar = net.stats(h).float().chunk(2, 1)
        noise = torch.randn(mu.shape, device=x.device, generator=rng)
        logits = net.decode(mu + noise * (0.5 * logvar).exp(), y)
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum")
        # Keep unit KL weight. Absolute error discourages blurry averages of different strokes.
        recon = recon + 5 * F.l1_loss(logits.float().sigmoid(), x, reduction="sum")
        kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum()
        return (recon + kl) / len(x)

    def draw(self, y, rng):
        z = torch.randn((len(y), VAE.latent), device=y.device, generator=rng)
        return self.net.decode(z, y).float().sigmoid()

