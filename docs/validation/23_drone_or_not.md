# 23. Drone or not, from the Doppler picture: St Andrews, 24 and 94 GHz

**Outcome: beta.** `radarbench.dronebird` tells hovering drones from birds, scenery, noise and other objects, and met all 19 rules of its exam. But the exam is close to its training recordings:
same site, same two days, and all its moving drones come from a flying session that is also in training. **Without that session, moving drones with a faint echo are found only 42 % of the time.**

!!! warning "Known fault, found 25 December 2026: visible background noise is taken for a drone"
    In the training pictures only drones had background noise bright enough to see. Birds, scenery and empty air were black behind the object, so the models learned
    that a lit background means "drone". The exam pictures share this, so **the exam below could not show it**. With 6 to 10 dB of visible noise added to the pictures, the supplied models call
    76 to 97 % of birds, all scenery and 71 to 98 % of empty air a drone. Do not use them on another radar unless empty air comes out black
    (`floor_db` above the noise in `doppler_picture`) and you have checked them on empty air. A fix needs training in which the background looks the same for every kind of object.

## Why it can work

Every moving part shifts the echo's frequency by \(f_d = 2v/\lambda\), where \(v\) is its speed along the line of sight and \(\lambda\) the wavelength. A **Doppler picture** shows these
speeds against time. The body of a drone is a steady line; its blades are short flashes on both sides, every few milliseconds. A bird's wings are slower and less even.

## The recordings

The pictures of [Zenodo 15224888](https://zenodo.org/records/15224888) (Z. Guo, University of St Andrews, CC BY 4.0) are 0.25 s each, cut out object by object by the authors: five drone models, birds, scenery ("clutter"),
noise and other objects ("non-drone"). `split.json` names every recording and its use.

| radar | used for | drone recordings | other recordings | pictures |
|---|---|---|---|---|
| 94 GHz | training | 66 | 43 | 11,231 |
| 24 GHz | training | 35 | 38 | 8,500 |
| 24 GHz | **final exam** | 35 | 32 | 6,361 |

A drone-day recording that also holds pictures of empty noise counts on both sides, so the exam has 64 recordings, not 67. The 24 GHz recordings were divided by file name and flight notes before any of their pictures was opened.

## The chain

1. One look is one picture. The columns next to every 64th sweep are redrawn from their neighbours: the 94 GHz radar slips there, and the slips look like blade flashes. This is
   done to every picture, so the repair gives nothing away.
2. 32 numbers are measured (`look_features`): how far each band of speeds stands above the noise, how evenly it flashes, how both sides of the body line compare, how steady the line is.
3. Boosted decision trees (LightGBM, three random starts) turn them into log-odds.
4. The last 12 looks of the track, about 2 s, are averaged. Above 0 means drone. Only the past is used.

## Three things that mattered

* **Faint echoes.** As a drone flies away its blades sink into the noise before its body does. Each training picture is therefore also used 5 to 25 dB weaker, with recorded noise added:
  \(P_\text{weak} = P\,10^{-A/10} + P_\text{noise}\). In cross-validation at 94 GHz this raised the drones found from 62 % to 97.5 % where the body stands 8 to 12 dB above the noise; at 24 GHz from 34 % to 71 %.
* **The day of the recording.** Birds were recorded on 6 February 2024 and drones on 1 March 2024. The noise level alone was enough to pick out 94 % of the hovering drones at 94 GHz, so the three numbers that
  describe it are left out. Noise recorded on the drone day is never called a drone. Other traces of the day cannot be ruled out.
* **What did not help.** Features of how the body's speed changes along the track gave no gain and are not used.

## Result of the final exam

Scored on 23 December 2026, with the original code and again with the code of this repository (same trees, same figures). Rates are averaged over recordings; intervals are 95 %, over recordings.

| | result | pass mark |
|---|---|---|
| average of "drones found" and "others left alone" (guessing: 50 %) | **98.1 %** [94.6, 100.0] | 95 %, lower end 90 % |
| hovering drones found (29 recordings) | 100 % | 95 % |
| moving drones found (6 recordings) | 96.2 % | 85 % |
| called a drone: bird (13 recordings) / clutter (1) / noise (3) / non-drone (29) | 3.8 / 0 / 0 / 3.5 % | 5 % each |
| the same pictures 5 to 25 dB weaker: hovering / moving found | 100 / 91.8 % | 90 / 80 % |
| the same, called a drone: bird / clutter / noise / non-drone | 3.8 / 0 / 0 / 3.5 % | 5 % each |
| drone model left out of training: Evo II / M210 / Mavic 3, Mini 2, H520E | 93.3 / 93.7 / 100 % | 85 % |

**Without recordings of its own** (trained on 94 GHz alone, not judged) the balanced figure on the 24 GHz radar is 95.0 % [89.8, 98.6], but only 64 % of the moving drones are found, and 9 to 14 % of the birds are called drones (it varies with the random weakening).
A new radar needs its own recordings.

## How much the exam leans on its training recordings

The 24 GHz recordings were divided one by one, not by flying session, and two radars ran side by side. So:

* **44 of the 64 exam recordings were filmed at the same moment** as a 94 GHz recording used for training: the same object, seen by the other radar.
* **All twelve 24 GHz recordings of moving drones**, six in training and six in the exam, are one session of six minutes with an Evo II and an M210 in the air together, often seconds apart.

The model was trained again without them and scored on the same exam:

| training recordings | average | moving drones found | the same, 5 to 25 dB weaker: average | moving found |
|---|---|---|---|---|
| all | 98.1 % | 96.2 % | 97.7 % | 91.8 % |
| without the 49 simultaneous 94 GHz ones | 98.0 % | 95.9 % | 97.7 % | 92.1 % |
| also without the shared session | 97.2 % [93.2, 99.8] | 85.3 % | 93.4 % | **41.6 %** |

The simultaneous recordings make no difference. The shared session does: without it no 24 GHz training recording shows a moving drone, and faint moving drones are mostly missed. Hovering drones stay at 100 %.
**Read the moving-drone figures as "with moving drones of this kind in training", not as a promise for new flights.**

**The false alarms** come from two recordings. One "non-drone" (`2024-02-06_12-42-07`) is called a drone throughout: a very strong, perfectly regular pattern of unknown origin. One bird recording of four pictures is wrong in two of them, which alone makes the 3.8 % (by picture: 0.9 % of 211).

**Speed.** The pictures carry no distance, so the body's speed could not be compared with a distance track here. On two raw 24 GHz recordings
([Zenodo 18507635](https://zenodo.org/records/18507635)) Doppler and change of distance agreed within 0.08 m/s (median, almost all at 1 to 2 m/s); that check used other code, which is not part of RadarBench.

## After the exam: fainter blades in flight

Compared at the **same strength of the body**, drones in flight are missed far more often than hovering ones, so faintness alone is not the reason. For the same two models, the bands next to the body line stand 3 to 8 dB lower in flight.
A classifier trained mostly on hovering drones expects stronger blades than it gets.

`fade_blades` therefore makes training copies in which only the blades are weaker (0 to 12 dB) and the body stays; birds and all other objects are treated the same way. Tested on every recording with **whole flying sessions held out**
(20 sessions, five folds, both radars), so that the moving drones scored at 24 GHz come from a flight that was not trained on:

| | without fading | with fading |
|---|---|---|
| 24 GHz, moving drones found (12 recordings, one session) | 87.2 % | **90.6 %** (gain 3.4 [0.9, 6.8]) |
| the same, 5 to 25 dB weaker | 48.8 % | **59.9 %** (gain 11.1 [5.1, 18.8]) |
| 24 GHz, other objects called a drone (as recorded / weaker) | 1.5 / 1.5 % | 1.5 / 1.5 % |
| 94 GHz, moving drones found (as recorded / weaker) | 98.6 / 96.4 % | 99.0 / 97.0 % |
| 94 GHz, other objects called a drone (as recorded / weaker) | 1.2 / 4.8 % | 2.0 / 5.4 % |
| hovering drones found, both radars | 98 to 100 % | 98 to 100 % |

None of the 12 moving recordings got worse. The price is paid at 94 GHz: scenery called a drone rises from 2.5 to 16 % (five recordings). **This is not an exam.** The idea came from looking at this very flight, no recording is left untouched,
and one flight cannot stand for all. Faint drones in motion are still missed four times in ten.

`tests/evidence/dronebird/model_faded/` holds a model trained this way on all recordings; `fading.json` holds the figures; `sa.flight_folds` and `sa.cross_validate` repeat them.

## Read this before you rely on it

* **Order of events.** The pass marks were fixed before any exam picture was opened, but in working notes outside this repository. They arrived here together with the results, so the history here does not prove it.
* **Two earlier versions** were scored on other recordings of the same collection. The first missed two of its five marks, the second met its four; `results.json` keeps their numbers. The pictures were chosen for this third exam after that.
* **Same site, same two days, same drones and birds** in training and exam, and shared flights as above. Scenery was tested on one recording and empty noise on three.
* **The objects had been cut out** by the authors. Finding and following an object is not tested.
* `doppler_picture` makes such a picture from raw samples. It is checked on simulated echoes, not against the authors' pictures.

## Repeat it

```python
from radarbench import dronebird
from radarbench.validation import st_andrews as sa
from radarbench.validation.evidence import load

if __name__ == "__main__":  # the pictures are read by several processes
    split = load(f"{sa.EVIDENCE}/split.json")
    exam = sa.table("24GHz", split["24GHz"]["exam"])
    model = dronebird.DroneClassifier.load(f"{sa.EVIDENCE}/model")
    print(sa.exam(model, exam, set(split["moving"]["24GHz"])))
```

`sa.train` trains the model again from the practice recordings. The trained model in `tests/evidence/dronebird/model/` was made from the St Andrews pictures ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): credit them if you use it.
