"""CLIP-only person re-identification (no V-JEPA, no pose tokens, no world model).
Pose is used only to choose the four different frames. Frame sets:
  'diverse4'       : the 4 frames with the most different body poses
  'diverse4_even4' : those 4 frames plus 4 evenly spaced frames (8 in total)"""
import math, time, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import wmreid as W, wmpose as WP

DEV = W.DEV
MODES = ('diverse4', 'diverse4_even4')


def get_frames(d, pose, c, mode, rng=None):
    """Frames (uint8, T x 128 x 64 x 3) of clip c. rng given = training (random choices); None = fixed choice for testing."""
    sel, _ = WP.select_frames(d, pose, c, rng=rng)
    if mode == 'diverse4_even4':
        if rng is None: ex = WP.even_frames(d, c)
        else:
            a, b = int(d['start'][c]), int(d['start'][c + 1]); e = np.linspace(a, b, 5)
            ex = np.array([min(b - 1, int(rng.uniform(e[t], e[t + 1]))) for t in range(4)])
        sel = np.concatenate([sel, ex])
    return d['frames'][sel]


def batch(d, pose, cids, mode, rng=None):
    return torch.stack([W.to_tensor(get_frames(d, pose, c, mode, rng)) for c in cids]).to(DEV)


@torch.no_grad()
def embed(net, d, pose, clip_ids, mode, bs=16):
    """Clip vector = average of the normal and the mirrored view."""
    net.eval(); outs = []
    for s in range(0, len(clip_ids), bs):
        x = batch(d, pose, clip_ids[s:s + bs], mode)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
            b = F.normalize(net(x)[1].float(), dim=1) + F.normalize(net(x.flip(-1))[1].float(), dim=1)
        outs.append(F.normalize(b, dim=1).cpu().numpy())
    return np.concatenate(outs)


def train(d, pose, train_p, epochs, out_dir, mode, name='openai/clip-vit-base-patch16', P=8, K=4,
          lr_back=1e-5, lr_head=1e-3, seed=0, log=print, ckpt_every=5, tag='run'):
    """Fine-tune the whole CLIP image model (identity loss with label smoothing + batch-hard triplet loss)."""
    W.seed_all(seed); rng = np.random.RandomState(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    label = {p: i for i, p in enumerate(train_p)}
    clips_of = {p: np.where(d['pid'] == p)[0] for p in train_p}
    net = W.ReIDNet(len(train_p), name).to(DEV)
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
        rng = np.random.RandomState(seed + ep0); log('resumed from epoch %d' % ep0)
    for ep in range(ep0, epochs):
        net.train(); t0 = time.time(); tl = []
        order = rng.permutation(train_p)
        for it in range(iters):
            ps = order[it * P:(it + 1) * P]
            if len(ps) < P: ps = rng.choice(train_p, P, replace=False)
            cids, yy = [], []
            for p in ps:
                for c in rng.choice(clips_of[p], K, replace=True): cids.append(c); yy.append(label[p])
            x = W.augment(batch(d, pose, cids, mode, rng), rng)
            y = torch.tensor(yy, device=DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                f, b, lg = net(x)
            loss = F.cross_entropy(lg.float(), y, label_smoothing=0.1) + W.triplet_hard(f.float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step(); tl.append(loss.item())
        rec = {'epoch': ep + 1, 'loss': float(np.mean(tl)), 'sec': time.time() - t0}
        hist.append(rec); log(json.dumps({k: round(v, 3) for k, v in rec.items()}))
        if (ep + 1) % ckpt_every == 0 or ep + 1 == epochs:
            torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'ep': ep + 1, 'hist': hist}, ck)
    return net, hist