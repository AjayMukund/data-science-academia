"""When an AI's answer is marked wrong, is it the AI or the answer key?
Usage: python regrade.py <cifar-10-python.tar.gz> <cifar10h-counts.npy> <cifar10_resnet20-4118986f.pt> [out.json]
CIFAR-10 test set (10,000 tiny photos, official answers), CIFAR-10H (about 51 people named each photo), ResNet-20 (public weights)."""
import json, pickle, sys, tarfile
import numpy as np, torch
from torch import nn
class Safe(pickle.Unpickler):
    def find_class(s, m, n):
        if (m, n) in (("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")): return super().find_class(m, n)
        raise ValueError((m, n))
class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.conv1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.bn1 = nn.BatchNorm2d(o); s.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.bn2 = nn.BatchNorm2d(o)
        s.downsample = nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o)) if st != 1 or i != o else None
    def forward(s, x): y = s.bn2(s.conv2(torch.relu(s.bn1(s.conv1(x))))); return torch.relu(y + (x if s.downsample is None else s.downsample(x)))
class Net(nn.Module):
    def __init__(s, n=3):
        super().__init__(); s.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False); s.bn1 = nn.BatchNorm2d(16)
        for k, (i, o, st) in enumerate(((16, 16, 1), (16, 32, 2), (32, 64, 2)), 1): setattr(s, "layer%d" % k, nn.Sequential(Block(i, o, st), *[Block(o, o, 1) for _ in range(n - 1)]))
        s.fc = nn.Linear(64, 10)
    def forward(s, x): return s.fc(s.layer3(s.layer2(s.layer1(torch.relu(s.bn1(s.conv1(x)))))).mean((2, 3)))
torch.set_num_threads(4); N = "plane car bird cat deer dog frog horse ship truck".split()
b = Safe(tarfile.open(sys.argv[1]).extractfile("cifar-10-batches-py/test_batch"), encoding="bytes").load(); key = np.array(b[b"labels"]); X = b[b"data"].reshape(-1, 3, 32, 32)
c = np.load(sys.argv[2], allow_pickle=False); n = c.sum(1); crowd = c.argmax(1); I = np.arange(len(key)); assert len(key) == len(c) == 10000
net = Net().eval(); net.load_state_dict(torch.load(sys.argv[3], map_location="cpu", weights_only=True)); mean = torch.tensor([.4914, .4822, .4465]).view(3, 1, 1); sd = torch.tensor([.2023, .1994, .2010]).view(3, 1, 1)
with torch.no_grad(): P = torch.cat([net((torch.tensor(X[i:i + 500]).float() / 255 - mean) / sd).softmax(1) for i in range(0, 10000, 500)]).numpy()
ai = P.argmax(1); W = np.where(ai != key)[0]; sh = lambda who: c[I, who] / n
people_ai, people_key = sh(ai), sh(key); print("photos 10000, votes", int(n.sum()), "median per photo", np.median(n)); print("AI right by the key: %d" % (ai == key).sum(), "| marked wrong:", len(W))
print("average person agrees with the key: %.3f" % (c[I, key].sum() / n.sum()), "| crowd's top answer differs from the key:", (crowd != key).sum())
more = W[people_ai[W] > people_key[W]]; maj = W[people_ai[W] > .5]; split = W[(people_key[W] < .8)]; sure = W[people_key[W] >= .95]
print("of the marked-wrong: more people side with the AI than the key:", len(more), "| over half side with the AI:", len(maj), "| people themselves split (key under 80%):", len(split), "| people 95%+ sure of the key:", len(sure))
lucky = np.where((ai == key) & (crowd != key))[0]; print("AI right by the key, but the crowd says otherwise:", len(lucky)); print("AI right by the crowd's top answer:", (ai == crowd).sum())
print("crowd differs AND at least 80%% agree on another answer: %d; AI sides with the crowd in %d" % (((crowd != key) & (sh(crowd) >= .8)).sum(), ((crowd != key) & (sh(crowd) >= .8) & (ai == crowd)).sum()))
print("AI sure (90%%+) and marked wrong: %d, of which more people side with the AI %d" % ((P[W].max(1) >= .9).sum(), (P[more].max(1) >= .9).sum()))
rows = [dict(i=int(i), key=N[key[i]], ai=N[ai[i]], conf=round(float(P[i, ai[i]]), 3), votes={N[k]: int(c[i, k]) for k in np.argsort(-c[i]) if c[i, k]}) for i in more[np.argsort(-people_ai[more])]]
for r in rows[:16]: print(r)
json.dump(dict(wrong_ids=W.tolist(), right=int((ai == key).sum()), wrong=len(W), people=float(c[I, key].sum() / n.sum()), crowd_differs=int((crowd != key).sum()), side_ai=len(more), split=len(split), sure=len(sure), lucky=len(lucky), right_by_crowd=int((ai == crowd).sum()), rows=rows), open(sys.argv[4] if len(sys.argv) > 4 else "regrade.json", "w"), indent=1)
