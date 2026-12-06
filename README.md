# Camera-Normalized World Model for Person Re-Identification

Can a model look at a short clip of a stranger on camera 1 and pick that exact person out of 150 clips on camera 2? That is person re-identification (ReID), and this repo is our attempt at doing it properly on the iLIDS-VID dataset. We stacked six ideas into one model, tested everything on the standard protocol, and then took each idea out one by one to see which ones were actually pulling their weight. Spoiler: some were, some were not, and we are not going to pretend otherwise.

**Headline numbers (150 test people the model never saw during training):**

| | Rank-1 | mAP |
|---|---|---|
| Our full model, clean splits 1-9 | **93.7** | **96.3** |
| Our full model, all 10 splits | 93.2 | 95.9 |
| Same V-JEPA 2 features, zero training | 7.2 | 13.8 |

---

## The problem, in plain words

Two cameras film the same hallway. Someone walks past camera 1. Later you want to know which of the people on camera 2 is that same person. Sounds easy, but the two cameras have different lighting, angles and colors, the crops are tiny (64 by 128 pixels), and everyone is wearing a dark jacket. The model has to turn each clip into one vector, and clips of the same person should land close together while clips of different people land far apart.

## The squad: six parts, one model

| Part | What it does |
|---|---|
| **Body pose** | Finds 12 joints (shoulders, elbows, wrists, hips, knees, ankles) per frame, centers them on the hips and divides by torso length so size and position stop mattering. The pose becomes extra tokens the model can read. |
| **Four different frames** | Instead of random or evenly spaced frames, we pick the 4 frames from each clip whose poses differ the most (different steps of the walk). More info per frame. |
| **CLIP** | A strong image model. It reads 8 frames per clip (the 4 pose-diverse ones plus 4 evenly spaced) and brings the appearance game. |
| **V-JEPA 2** | A video model from Meta. It reads the 4 different frames and is fine-tuned on the last 12 of its 24 blocks. |
| **World model** | A small predictor that tries to guess the video state of the second half of a clip from the first half plus the poses. It trains alongside the ReID goal. |
| **Camera normalization** | Every camera has its own feature average and spread. We measure those on training people only and strip them out, both inside the model and on the final vector. This is the "camera bias" idea the whole project started from. |

All of it feeds a small two-layer fusion network that outputs one vector per clip. Training uses an identity loss (who is this) plus a triplet loss (same person close, different person far), 8 people times 4 clips per step, 30 epochs, with horizontal flips (the pose gets mirrored too). One full training run is about 30 minutes on a T4.

## The data and how we tested it

iLIDS-VID: 300 people, 2 cameras, one clip per person per camera, 600 clips total, 42,459 frames. Clips run from 22 to 192 frames (71 on average).

We used the standard protocol: 10 random splits, each with 150 people for training and 150 totally different people for testing. Camera 1 clips are queries against camera 2 clips and then the reverse, and we average both directions. No test person ever shows up in training, and the camera statistics come from training people only.

One honesty note: split 0 was used while we were designing the final model. So the clean number is the average over splits 1 to 9 (93.7 Rank-1). We still show all 10 splits (93.2), because hiding the weak split would be cringe. Split 0 is the lowest one at 88.0 Rank-1.

We report Rank-1 (is the first answer the right person), Rank-5/10/20 (is the right person in the first 5/10/20), and mAP (does the model rank all correct clips early).

## How the pipeline works

**1. Pose.** MediaPipe Pose (heavy) on crops this small struggles, so each crop is enlarged 4 times and padded with a grey border first. About 72% of frames end up with a usable pose (at least 8 joints clearly visible). The rest get a "missing pose" token so the model knows there is nothing there.

**2. Four different frames.** For each clip we keep adding the frame that is farthest (in normalized pose) from the ones already picked, until we have 4. For 550 of the 600 clips all four frames came from pose; the other 50 are filled with evenly spaced frames. The picked frames really are more varied: pose distance 0.51 versus 0.36 for evenly spaced. During training we pick from a random half of the good frames so the model sees different frames every epoch.

![Four different frames versus evenly spaced](figures/frames.png)

**3. The model.** V-JEPA 2 reads the 4 frames and CLIP reads 8. Their features go through camera normalization, get projected into the same size, and join the pose tokens in the fusion network. The world-model loss (small weight) and an extra identity head on the CLIP features train alongside the main losses. The final vector joins the fused part and the CLIP part, and then gets one more camera normalization.

**4. Matching.** Cosine similarity between the query vector and every clip from the other camera, sort, done.

## Results

### Main result

| | Rank-1 | Rank-5 | Rank-10 | Rank-20 | mAP |
|---|---|---|---|---|---|
| Splits 1-9 (clean) | 93.7 +- 1.6 | 99.3 +- 0.9 | 99.6 +- 0.5 | 100.0 | 96.3 +- 1.1 |
| All 10 splits | 93.2 +- 2.3 | 99.1 +- 1.0 | 99.6 +- 0.5 | 100.0 | 95.9 +- 1.5 |
| All 10, no camera normalization on the final vector | 92.4 +- 2.1 | 98.8 +- 1.1 | 99.5 +- 0.6 | 99.7 | 95.3 +- 1.5 |

Mean +- standard deviation over splits. The right person is in the top 5 answers about 99% of the time.

### V-JEPA 2 with zero training

Before training anything we fed our four frames to V-JEPA 2 and matched the raw features. This is the "starting line".

| Features | Rank-1 (diverse frames) | mAP (diverse) | Rank-1 (even frames) | mAP (even) |
|---|---|---|---|---|
| Raw | 1.9 | 6.1 | 0.9 | 4.7 |
| Camera average removed | 6.7 | 12.5 | 7.0 | 13.6 |
| Full camera normalization | 7.2 | 13.8 | 7.4 | 14.9 |

Raw features are basically chance. Camera normalization alone nearly quadruples Rank-1 (1.9 to 7.2), which is the original camera-bias story and it holds up. But 7.2 is still bad, and the pose-diverse frames do not help when the model is not trained. Training is what takes us from 7 to 93.

### Ablation: what is actually doing the work?

We trained the full model again with exactly one part removed, on splits 1, 2 and 3, same settings and seed.

| Model | Rank-1 | mAP | Change in Rank-1 |
|---|---|---|---|
| Full model | 93.7 | 95.9 | - |
| No camera normalization | 92.4 | 95.2 | -1.2 |
| No pose tokens | 92.7 | 95.3 | -1.0 |
| No four different frames (evenly spaced instead) | 92.8 | 95.4 | -0.9 |
| No world model | 93.3 | 96.0 | -0.3 |
| No V-JEPA 2 | 93.2 | 96.0 | -0.4 |
| No CLIP | 64.0 | 74.7 | -29.7 |

![Ablation chart](figures/ablation.png)

Plot twist time, and we are going to be straight about it:

- **CLIP is the main character.** Take it out and Rank-1 drops by about 30 points. Most of the accuracy lives there.
- **Camera normalization, pose tokens and four different frames each add roughly one point.** Training the same model twice changes Rank-1 by up to about a point on a split, so this is "probably helps a little", not "proven". On the plus side, none of the three was better when removed on any of the three splits.
- **The world model and V-JEPA 2 show no measurable gain.** Removing either one lands inside the noise. Without CLIP, the V-JEPA side alone only reaches 64.0 Rank-1, which tells us a big video model is starving with only 150 training people.

So the six-part model works and clears 90, but we are not going to claim every part earns its seat.

### More training people help

Same model, split 1, same 150 test people, equal number of training steps, only the number of training people changes.

| Training people | Rank-1 | Rank-5 | mAP |
|---|---|---|---|
| 50 | 83.0 | 98.3 | 89.5 |
| 100 | 90.7 | 98.7 | 94.3 |
| 150 | 93.0 | 99.3 | 95.8 |

![Learning curve](figures/learning_curve.png)

Each extra chunk of people helps, but the gains shrink (+7.7, then +2.3). One split only, so read it as a trend. The model is data-limited, which is why a bigger dataset is the obvious next move.

## The demo

The demo notebook lets you pick any of the 150 test people and a camera to search in. The query is that person's clip from the other camera. It ranks all 150 clips and shows the top 5, with the four different frames and the query's normalized body pose, and it saves the picture.

On split 1, over all queries in both directions, the model gets 93.0 Rank-1 and 95.8 mAP.

![Match curve](figures/demo_match_curve.png)

*How often the true match is inside the top k answers: first for 93% of queries, inside the top 5 for 99%.*

Not every query is a win, and the picture above is the proof. Rank-1 is about 93, not 100, so some people get missed, usually when someone else is dressed almost the same.

## Limits (the honest section)

- The ablation uses 3 splits and the training noise is about 1 point, so only the big effects (CLIP) are clear-cut.
- V-JEPA 2 and the world model did not add a measurable gain in our setup.
- About 28% of frames have no clear pose on crops this tiny.
- Split 0 shaped our design decisions, so its score (88.0 Rank-1) is not a clean test.
- One dataset, two cameras. Other datasets might behave differently.
- It works on person crops from these cameras, not on raw video of arbitrary scenes.

## Where stuff lives

- `notebooks/` - the four notebooks: part 1 (pose, frames, V-JEPA baseline, main result on 10 splits), part 2 (ablations), part 3 (learning curve and summary), part 4 (demo), all with outputs.
- `code/` - the three small libraries behind them: data and scoring, pose and frame selection, and the model with its training loop.
- `results/` - every run saved as JSON, plus the summary file with all the numbers.
- `figures/` - every picture used above.
- `features/` - pose, the chosen frames and the saved clip vectors.