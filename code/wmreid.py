"""Shared code for the standard-protocol iLIDS-VID experiments (WorldModel_ReID project)."""
import os, re, json, time, random, tarfile, zipfile, math
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMG_H, IMG_W = 256, 128          # size fed to the network (clips are stored at 128 x 64 and enlarged on the GPU)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- data
def _natural(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', Path(p).name)]


def unpack(archive, out_dir):
    out_dir = Path(out_dir)
    if any(out_dir.rglob('sequences')):
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    a = str(archive)
    if a.endswith(('.tar', '.tgz', '.tar.gz')):
        with tarfile.open(a) as t: t.extractall(out_dir)
    elif a.endswith('.zip'):
        with zipfile.ZipFile(a) as z: z.extractall(out_dir)
    else:
        raise ValueError('Unknown archive type: ' + a)


def load_clips(data_dir, cache=None):
    """Returns dict: frames (N,128,64,3 uint8), start (n_clips+1,), cam (n_clips,), pid (n_clips,), names."""
    from PIL import Image
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    root = sorted(p for p in Path(data_dir).rglob('sequences') if p.is_dir())[0]
    cams = sorted(p for p in root.iterdir() if p.is_dir())
    assert len(cams) == 2, 'expected 2 cameras, found %d' % len(cams)
    persons = sorted(set.intersection(*[{q.name for q in c.iterdir() if q.is_dir()} for c in cams]))
    frames, start, cam, pid = [], [0], [], []
    for pi, pname in enumerate(persons):
        for ci, c in enumerate(cams):
            files = sorted((f for f in (c / pname).iterdir() if f.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'}), key=_natural)
            for f in files:
                im = Image.open(f).convert('RGB')
                if im.size != (64, 128): im = im.resize((64, 128))
                frames.append(np.asarray(im))
            start.append(len(frames)); cam.append(ci); pid.append(pi)
    d = dict(frames=np.stack(frames), start=np.array(start), cam=np.array(cam), pid=np.array(pid), names=np.array(persons))
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True); np.savez(cache, **d)
    return d


def make_splits(n_people, n_splits=10, seed=0):
    """10 random half/half splits of the people (the usual iLIDS-VID protocol)."""
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(n_splits):
        perm = rng.permutation(n_people)
        h = n_people // 2
        out.append((np.sort(perm[:h]), np.sort(perm[h:])))
    return out


# ---------------------------------------------------------------- evaluation
def evaluate(qf, gf, qid, gid, ranks=(1, 5, 10, 20)):
    """Cosine similarity. Rank-k (CMC) and mAP. qf,gf: numpy (n,d)."""
    qf = qf / (np.linalg.norm(qf, axis=1, keepdims=True) + 1e-12)
    gf = gf / (np.linalg.norm(gf, axis=1, keepdims=True) + 1e-12)
    sim = qf @ gf.T
    order = np.argsort(-sim, axis=1)
    match = (gid[order] == qid[:, None])
    cmc = np.zeros(len(gid)); aps = []
    for i in range(len(qid)):
        hits = np.where(match[i])[0]
        if len(hits) == 0: continue
        cmc[hits[0]:] += 1
        aps.append(np.mean([(k + 1) / (h + 1) for k, h in enumerate(hits)]))
    cmc /= len(aps)
    r = {'rank%d' % k: 100 * float(cmc[min(k, len(cmc)) - 1]) for k in ranks}
    r['mAP'] = 100 * float(np.mean(aps))
    return r


def cam_norm(feats, cams, fit_idx, mode):
    """Camera normalization. Mean/std per camera are measured on the training people only."""
    if mode == 'none': return feats
    out = feats.copy()
    for c in (0, 1):
        m = feats[fit_idx][cams[fit_idx] == c].mean(0)
        s = feats[fit_idx][cams[fit_idx] == c].std(0) + 1e-6
        sel = cams == c
        out[sel] = feats[sel] - m if mode == 'centre' else (feats[sel] - m) / s
    return out


def split_scores(feats, d, train_p, test_p, mode='none'):
    """cam 0 = probe, cam 1 = gallery, on the test people. Both directions averaged."""
    cams, pid = d['cam'], d['pid']
    tr_idx = np.where(np.isin(pid, train_p))[0]
    f = cam_norm(feats, cams, tr_idx, mode)
    te = np.isin(pid, test_p)
    res = []
    for qc in (0, 1):
        q = np.where(te & (cams == qc))[0]; g = np.where(te & (cams == 1 - qc))[0]
        res.append(evaluate(f[q], f[g], pid[q], pid[g]))
    return {k: float(np.mean([r[k] for r in res])) for k in res[0]}, res[0]


# ---------------------------------------------------------------- model
def clip_vit(name='openai/clip-vit-base-patch16'):
    from transformers import CLIPVisionModel, CLIPVisionConfig
    if name == 'tiny':  # random small model, for code tests only
        return CLIPVisionModel(CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                                num_attention_heads=2, image_size=224, patch_size=16, projection_dim=16))
    return CLIPVisionModel.from_pretrained(name)


class ReIDNet(nn.Module):
    def __init__(self, n_ids, name='openai/clip-vit-base-patch16'):
        super().__init__()
        self.vit = clip_vit(name)
        dim = self.vit.config.hidden_size
        self.neck = nn.BatchNorm1d(dim); self.neck.bias.requires_grad_(False)
        self.cls = nn.Linear(dim, n_ids, bias=False)
        nn.init.normal_(self.cls.weight, std=0.001)
        self.register_buffer('mean', torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(CLIP_STD).view(1, 3, 1, 1))

    def frames(self, x):
        """x: (B,T,3,h,w) float in 0..1 -> (B,dim) average over the frames."""
        B, T = x.shape[:2]
        x = x.flatten(0, 1)
        x = F.interpolate(x, size=(IMG_H, IMG_W), mode='bilinear', align_corners=False)
        x = (x - self.mean) / self.std
        o = self.vit(pixel_values=x, interpolate_pos_encoding=True).pooler_output
        return o.view(B, T, -1).mean(1)

    def forward(self, x):
        f = self.frames(x)
        b = self.neck(f)
        return f, b, self.cls(b)


# ---------------------------------------------------------------- clips
def to_tensor(frames_u8):
    return torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().div(255)


def sample_train(d, clip_i, T, rng):
    """One random frame from each of T equal parts of the clip."""
    a, b = d['start'][clip_i], d['start'][clip_i + 1]
    n = b - a
    edges = np.linspace(0, n, T + 1)
    idx = [a + min(n - 1, int(rng.uniform(edges[t], edges[t + 1]))) for t in range(T)]
    return d['frames'][idx]


def sample_eval(d, clip_i, T, shift, n_shifts):
    """T evenly spread frames; `shift` moves the choice inside each part (several shifts are averaged)."""
    a, b = d['start'][clip_i], d['start'][clip_i + 1]
    n = b - a
    edges = np.linspace(0, n, T + 1)
    fr = (shift + 0.5) / n_shifts
    idx = [a + min(n - 1, int(edges[t] + fr * (edges[t + 1] - edges[t]))) for t in range(T)]
    return d['frames'][idx]


def augment(x, rng, flip=True):
    """x: (B,T,3,h,w) on the GPU. Same flip / crop / erase for all frames of one clip."""
    B, T, C, H, W = x.shape
    out = x.clone()
    for i in range(B):
        if flip and rng.rand() < 0.5: out[i] = out[i].flip(-1)
        # random shift (pad 8% then crop back)
        ph, pw = int(H * 0.08), int(W * 0.08)
        p = F.pad(out[i], (pw, pw, ph, ph), mode='replicate')
        dy, dx = rng.randint(0, 2 * ph + 1), rng.randint(0, 2 * pw + 1)
        out[i] = p[:, :, dy:dy + H, dx:dx + W]
        # brightness / contrast
        out[i] = ((out[i] - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1)).clamp(0, 1)
        if rng.rand() < 0.5:  # random erasing
            eh, ew = int(H * rng.uniform(0.1, 0.4)), int(W * rng.uniform(0.2, 0.6))
            y, xx = rng.randint(0, H - eh + 1), rng.randint(0, W - ew + 1)
            out[i][:, :, y:y + eh, xx:xx + ew] = torch.rand(T, C, 1, 1, device=x.device)
    return out


@torch.no_grad()
def embed_clips(net, d, clip_ids, T=8, n_shifts=4, bs=8, use_bn=True, amp=True):
    """Embedding for each clip = average over n_shifts different frame choices."""
    net.eval()
    outs = []
    for s in range(0, len(clip_ids), bs):
        ids = clip_ids[s:s + bs]
        acc = 0
        for sh in range(n_shifts):
            x = torch.stack([to_tensor(sample_eval(d, i, T, sh, n_shifts)) for i in ids]).to(DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=amp and DEV == 'cuda'):
                f, b, _ = net(x)
            v = (b if use_bn else f).float()
            acc = acc + F.normalize(v, dim=1)
        outs.append((acc / n_shifts).cpu().numpy())
    return np.concatenate(outs)


# ---------------------------------------------------------------- training
def triplet_hard(f, y, margin=0.3):
    f = F.normalize(f, dim=1)
    dist = (2 - 2 * f @ f.T).clamp_min(1e-12).sqrt()
    same = y[:, None] == y[None, :]
    dp = (dist * same).max(1).values
    dn = (dist + 1e5 * same).min(1).values
    return F.relu(dp - dn + margin).mean()


def train(d, train_p, epochs, out_dir, name='openai/clip-vit-base-patch16', P=8, K=4, T=8,
          lr_back=1e-5, lr_head=1e-3, seed=0, val_p=None, log=print, ckpt_every=5, tag='run'):
    """Fine-tune CLIP ViT end to end. train_p: people used for training (labels = position in train_p).
    val_p: optional held-out people evaluated every few epochs (cam0 probe, cam1 gallery)."""
    seed_all(seed); rng = np.random.RandomState(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    label = {p: i for i, p in enumerate(train_p)}
    clips_of = {p: np.where(d['pid'] == p)[0] for p in train_p}
    net = ReIDNet(len(train_p), name).to(DEV)
    for fn in ('activation_checkpointing_enable', 'gradient_checkpointing_enable'):
        if hasattr(net.vit, fn):
            try: getattr(net.vit, fn)(); break
            except Exception: pass
    back = [p for p in net.vit.parameters() if p.requires_grad]
    head = [p for n, p in net.named_parameters() if not n.startswith('vit.') and p.requires_grad]
    opt = torch.optim.AdamW([{'params': back, 'lr': lr_back}, {'params': head, 'lr': lr_head}], weight_decay=1e-4)
    iters = max(1, len(train_p) // P); total = epochs * iters; warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    ck = out_dir / (tag + '_ckpt.pt'); ep0 = 0; hist = []
    if ck.exists():
        s = torch.load(ck, map_location=DEV)
        net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); ep0 = s['ep']; hist = s['hist']
        rng = np.random.RandomState(seed + ep0)
        log('resumed from epoch %d' % ep0)
    for ep in range(ep0, epochs):
        net.train(); t0 = time.time(); tl = []
        order = rng.permutation(train_p)
        for it in range(iters):
            ps = order[it * P:(it + 1) * P]
            if len(ps) < P: ps = rng.choice(train_p, P, replace=False)
            ci, yy = [], []
            for p in ps:
                for c in rng.choice(clips_of[p], K, replace=True): ci.append(c); yy.append(label[p])
            x = torch.stack([to_tensor(sample_train(d, c, T, rng)) for c in ci]).to(DEV)
            x = augment(x, rng); y = torch.tensor(yy, device=DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                f, b, lg = net(x)
            loss = F.cross_entropy(lg.float(), y, label_smoothing=0.1) + triplet_hard(f.float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step(); tl.append(loss.item())
        rec = {'epoch': ep + 1, 'loss': float(np.mean(tl)), 'sec': time.time() - t0}
        if val_p is not None and ((ep + 1) % 5 == 0 or ep + 1 == epochs):
            rec.update({'val_' + k: v for k, v in eval_people(net, d, val_p).items()})
        hist.append(rec); log(json.dumps({k: round(v, 3) for k, v in rec.items()}))
        if (ep + 1) % ckpt_every == 0 or ep + 1 == epochs:
            torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'ep': ep + 1, 'hist': hist}, ck)
    return net, hist


def eval_people(net, d, people, T=8, n_shifts=4):
    """Rank-k / mAP for a group of people, cam0 -> cam1 and back, averaged."""
    ids = np.where(np.isin(d['pid'], people))[0]
    f = embed_clips(net, d, ids, T=T, n_shifts=n_shifts)
    sub = {'cam': d['cam'][ids], 'pid': d['pid'][ids]}
    res = []
    for qc in (0, 1):
        q = sub['cam'] == qc; g = sub['cam'] == 1 - qc
        res.append(evaluate(f[q], f[g], sub['pid'][q], sub['pid'][g]))
    return {k: float(np.mean([r[k] for r in res])) for k in res[0]}
