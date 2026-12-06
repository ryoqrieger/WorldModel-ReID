"""Body pose, pose normalization and pose-diverse 4-frame selection (WorldModel_ReID project)."""
import time, json
from pathlib import Path
import numpy as np
from PIL import Image

JOINTS12 = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # shoulders, elbows, wrists, hips, knees, ankles
VIS_THR, MIN_JOINTS, MIN_TORSO_PX = 0.5, 8, 8.0
SCALE, PAD = 4, 0.30          # the detector sees the crop enlarged 4x with a 30% border (this worked best in the pose audit)
STRIDE = 3                    # pose is measured on every 3rd frame (these are the candidate frames)
K_SELECT, MIN_SEP = 4, 4
MODEL_URL = "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Heavy/resolve/main/pose_landmarker_heavy.task"


def make_input(rgb):
    h, w = rgb.shape[:2]
    im = Image.fromarray(rgb).resize((w * SCALE, h * SCALE), Image.BICUBIC)
    wu, hu = im.size
    px, py = int(round(PAD * wu)), int(round(PAD * hu))
    canvas = Image.new('RGB', (wu + 2 * px, hu + 2 * py), (124, 116, 104))
    canvas.paste(im, (px, py))
    return np.asarray(canvas), (px, py, wu + 2 * px, hu + 2 * py)


def to_crop_px(norm_xy, info):
    px, py, wc, hc = info
    return np.stack([(norm_xy[:, 0] * wc - px) / SCALE, (norm_xy[:, 1] * hc - py) / SCALE], axis=1)


def make_detector(model_path):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision as mpv
    opts = mpv.PoseLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=str(model_path)),
                                     running_mode=mpv.RunningMode.IMAGE, num_poses=1,
                                     min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3, min_tracking_confidence=0.3)
    lm = mpv.PoseLandmarker.create_from_options(opts)

    def detect(arr):
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(arr)))
        if not res.pose_landmarks: return None
        pts = res.pose_landmarks[0]
        return np.array([[p.x, p.y] for p in pts]), np.array([p.visibility for p in pts])
    return detect


def pose_one(detect, rgb):
    """-> (xy (33,2) in crop pixels, vis (33,)) or None."""
    inp, info = make_input(rgb)
    r = detect(inp)
    if r is None: return None
    return to_crop_px(r[0], info), r[1]


def normalize_pose(xy, vis):
    """xy (33,2) crop pixels -> P (12,2) centred on the hips and divided by the torso length, V (12,), torso length.
    Every person and every frame is expressed on the same scale, so only the body shape / stride phase is left."""
    mid_sh = xy[[11, 12]].mean(0); mid_hip = xy[[23, 24]].mean(0)
    torso = float(np.linalg.norm(mid_sh - mid_hip))
    P = (xy[JOINTS12] - mid_hip) / max(torso, 1e-6)
    return P, vis[JOINTS12], torso


def extract_all(d, detect, out_file, ckpt_every=25, log=print, stride=STRIDE):
    """Pose on every `stride`-th frame of every clip. Resumable. Saves arrays aligned to candidate frames."""
    out_file = Path(out_file)
    n_clips = len(d['pid'])
    part = out_file.with_suffix('.part.npz')
    done = {}
    if part.exists():
        z = np.load(part, allow_pickle=True); done = z['done'].item()
        log('resumed: %d clips already done' % len(done))
    t0 = time.time(); n0 = len(done)
    for c in range(n_clips):
        if c in done: continue
        a, b = int(d['start'][c]), int(d['start'][c + 1])
        gidx = np.arange(a, b, stride)
        P = np.zeros((len(gidx), 12, 2), np.float32); V = np.zeros((len(gidx), 12), np.float32); ok = np.zeros(len(gidx), bool)
        for j, g in enumerate(gidx):
            r = pose_one(detect, d['frames'][g])
            if r is None: continue
            p, v, torso = normalize_pose(*r)
            P[j], V[j] = p, v
            ok[j] = (v >= VIS_THR).sum() >= MIN_JOINTS and torso >= MIN_TORSO_PX
        done[c] = dict(gidx=gidx, P=P, V=V, ok=ok)
        if (len(done) % ckpt_every) == 0:
            np.savez(part, done=np.array(done, dtype=object))
            el = time.time() - t0; left = el / max(1, len(done) - n0) * (n_clips - len(done))
            log('clips %d/%d | %.1f min elapsed | about %.1f min left' % (len(done), n_clips, el / 60, left / 60))
    np.savez(part, done=np.array(done, dtype=object))
    save_pose(done, n_clips, out_file)
    return load_pose(out_file)


def save_pose(done, n_clips, out_file):
    order = range(n_clips)
    cs = np.cumsum([0] + [len(done[c]['gidx']) for c in order])
    np.savez(out_file, off=cs, gidx=np.concatenate([done[c]['gidx'] for c in order]), P=np.concatenate([done[c]['P'] for c in order]),
             V=np.concatenate([done[c]['V'] for c in order]), ok=np.concatenate([done[c]['ok'] for c in order]))


def load_pose(f):
    z = np.load(f); return {k: z[k] for k in z.files}


def clip_pose(pose, c):
    s, e = pose['off'][c], pose['off'][c + 1]
    return pose['gidx'][s:e], pose['P'][s:e], pose['V'][s:e], pose['ok'][s:e]


def pose_dist(P, V):
    """distance between two normalized poses over joints seen in both (visibility-weighted)."""
    ok = V >= VIS_THR
    both = ok[:, None, :] & ok[None, :, :]
    w = V[:, None, :] * V[None, :, :] * both
    diff2 = ((P[:, None] - P[None]) ** 2).sum(-1)
    D = np.sqrt((w * diff2).sum(-1) / (w.sum(-1) + 1e-6))
    D[both.sum(-1) < 6] = 0.0
    return D


def select_frames(d, pose, c, k=K_SELECT, rng=None, keep=0.5):
    """4 frames of clip c with different body poses (greedy farthest-point choice, in time order).
    rng given -> training: choose among a random half of the good frames (so each epoch sees different frames).
    Fewer than k good frames -> the rest are filled with evenly spaced frames. Returns (global frame indices, n_pose_chosen)."""
    gidx, P, V, ok = clip_pose(pose, c)
    cand = np.where(ok)[0]
    if rng is not None and len(cand) > k:
        cand = np.sort(rng.choice(cand, max(k, int(round(keep * len(cand)))), replace=False))
    sel = []
    if len(cand) >= 1:
        D = pose_dist(P[cand], V[cand])
        mid = np.argmin(D.sum(1)) if rng is None else rng.randint(len(cand))      # start from the most typical pose (test) / a random one (train)
        sel = [mid]
        while len(sel) < min(k, len(cand)):
            mind = D[:, sel].min(1)
            for s_ in sel: mind[s_] = -1
            for j in range(len(cand)):
                if any(abs(int(gidx[cand[j]]) - int(gidx[cand[s_]])) < MIN_SEP * 1 for s_ in sel): mind[j] = -1
            if mind.max() <= 0: break
            sel.append(int(np.argmax(mind)))
    chosen = [int(gidx[cand[s_]]) for s_ in sel]
    n_pose = len(chosen)
    a, b = int(d['start'][c]), int(d['start'][c + 1])
    if len(chosen) < k:
        ev = np.linspace(a, b - 1, k + 2)[1:-1].round().astype(int)
        for g in ev:
            if len(chosen) >= k: break
            if g not in chosen: chosen.append(int(g))
        i = a
        while len(chosen) < k: 
            if i not in chosen: chosen.append(i)
            i += 1
    return np.sort(np.array(chosen)), n_pose


def even_frames(d, c, k=K_SELECT):
    a, b = int(d['start'][c]), int(d['start'][c + 1])
    return np.linspace(a, b - 1, k + 2)[1:-1].round().astype(int)


def pose_spread(pose, d, c, frames):
    """how different are the poses of these frames? (mean pairwise normalized pose distance; NaN if poses are missing)"""
    gidx, P, V, ok = clip_pose(pose, c)
    pos = [int(np.argmin(np.abs(gidx - g))) for g in frames]
    if not all(ok[p] for p in pos): return np.nan
    D = pose_dist(P[pos], V[pos]); n = len(pos)
    return float(D[np.triu_indices(n, 1)].mean())
