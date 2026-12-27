import torch

from .models import amp


def moments(features, y):
    groups = [features[y == c] for c in range(26)]
    return (torch.stack([g.mean(0) for g in groups]),
            torch.stack([g.std(0, correction=0) for g in groups]))


def compute(y, probs, pred2, features, reference):
    y = y.long()
    pred = probs.argmax(1)
    counts = torch.bincount(y * 26 + pred, minlength=676).view(26, 26)
    mean, std = moments(features, y)
    real_mean, real_std = reference
    drift = ((mean - real_mean).square() + (std - real_std).square()).sum(1)
    spread = std.mean(1) / real_std.mean(1).clamp_min(1e-12)
    confidence = probs.gather(1, y[:, None]).flatten()
    return dict(read=(counts.diag() / counts.sum(1)).tolist(),
                read2=[(pred2[y == c] == c).float().mean().item() for c in range(26)],
                conf=[confidence[y == c].mean().item() for c in range(26)],
                spread=spread.tolist(), drift=drift.tolist(), confusion=counts.tolist())


def time_of_loss(rows):
    return [next((g for g, row in enumerate(rows) if row["read"][c] < 0.5), "never")
            for c in range(26)]


class Evaluator:
    @torch.inference_mode()
    def __init__(self, readers, x, y):
        self.cnn, self.mlp = readers
        with amp(x.device):
            self.reference = moments(torch.cat([self.cnn(b)[1] for b in x.split(512)]), y)

    @torch.inference_mode()
    def __call__(self, x, y):
        with amp(x.device):
            logits, features = zip(*(self.cnn(b) for b in x.split(512)))
            pred2 = torch.cat([self.mlp(b)[0] for b in x.split(512)]).argmax(1)
        return compute(y, torch.cat(logits).softmax(1), pred2,
                       torch.cat(features), self.reference)
