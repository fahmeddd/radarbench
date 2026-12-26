# 20. Naming road users, with groups found automatically: RadarScenes

**Outcome: stable, within the scope below.** `radarbench.roadusers` met all 23 rules of a bar set beforehand, on 28 recordings that had not been
downloaded when the bar and the model were fixed. They were scored once.

`radarbench.roadusers` is for research and offline analysis, not for use in a vehicle.

## What was wrong with the earlier test

Until now RadarBench's road-user classifier was scored on groups of points **drawn by people**, which a radar in use does not have. Its plain accuracy (74 %) was below
always answering "car" (80 %), and only 11 % of its "two-wheeler" answers were right. No pass mark had been written beforehand.

## A fair measure

* **F1, averaged over classes.** For one class, *precision* is the share of its answers that are right and *recall* the share of its true points that are
  found; \(F_1 = 2PR/(P+R)\) is high only if both are. The authors of RadarScenes [ask for](https://arxiv.org/abs/2104.02493) the plain average over the classes,
  counted per radar point, so that the many cars do not hide the few cyclists. They count six classes, the static background included.
* **Five moving classes** are averaged here. The background's F1 of 0.99 lifts every score; with it, `roadusers` has 0.811 on all 28 recordings and 0.805 on 22.
* **The reference is what published methods reach** on this dataset: Table I of [Zeller et al.](https://arxiv.org/abs/2212.03690) (22 of the 28 recordings) and
  Table II of [Kopp et al.](https://arxiv.org/abs/2311.07247) ("the validation set").
* **Whole objects** as well, because a user cares about "that is a cyclist", not about points.

## The chain

1. Points moving slower than 0.3 m/s over ground are background.
2. Points of one 0.2 s window that are near each other **and** move alike form a cluster.
3. 25 numbers are measured per cluster: size, count, speeds, reflectivity.
4. Clusters are followed from window to window, and the averages along the track become features.
5. So do 12 numbers about what else moved within 3 m and 8 m.
6. Boosted decision trees (LightGBM) name the cluster, and the answer is averaged along the track.

Only the past is used, with a delay of one window (a test cuts a recording short and checks that nothing before the cut changes). All choices were made by
cross-validation over whole recordings among the 130 training recordings: 0.74 there.

## Result on the 28 untouched recordings

| method | macro F1, five moving classes, per point | scored on |
|---|---|---|
| Kopp et al. 2023, best | **0.782** | the validation set |
| **RadarBench `roadusers`** | 0.774 [0.725, 0.797] | all 28 |
| **RadarBench `roadusers`** | 0.767 [0.70, 0.79] | the 22 of Zeller et al. |
| Gaussian Radar Transformer | 0.758 | the 22 |
| Kopp et al. 2023, single-task network | 0.754 | the validation set |
| RadarPNv2 | 0.702 | a different subset of the data (see below) |
| RadarPNv1 | 0.692 | a different subset of the data |
| Point Transformer | 0.618 | the 22 |
| Point Voxel Transformer | 0.490 | the 22 |

The five-class averages are worked out here from the per-class values that the papers print. This is **level with the good published methods, not better**: the differences are far smaller than the
uncertainty, and the best one found is above RadarBench. The inputs differ too. RadarBench looks back along each track; the three transformers use one scan from each of the four
sensors. Animals and "other" objects are left out of the scores, as is usual; the model calls most of their points a road user, and counting them as background would give 0.768 instead of 0.774.

**A mistake in the bar's reasoning.** The bar explains its limit of 0.70 by the two RadarPN scores "on the same recordings". They are not: Zeller et al. took them from the original authors'
confusion matrices, made on a different subset, and warn that an exact comparison is difficult. The bar also prints 0.489 where the last value is 0.490. The file is left as it was committed; the limit was met either way.

**What "23 of 23" means.** 15 of the rules test the classifier. Five count whether there are enough objects of each class, and three check the dataset's Doppler speeds (below), so the
classifier could not have failed those eight.

All 28 recordings (642,140 moving points; 95 % intervals over recordings):

| | score | reference |
|---|---|---|
| macro F1, moving classes | **0.774** [0.725, 0.797] | everything that moves is a car: 0.10; logistic regression on one window: 0.45 |
| car / large vehicle | 0.82 / 0.77 | |
| two-wheeler | 0.88 [0.68, 0.93] | |
| pedestrian / pedestrian group | 0.63 / 0.77 | |
| objects named correctly (the 935 with at least 20 points; 117 smaller ones are left out) | **81 %** [77, 84] | always "car": 57 % |
| average over classes of objects named correctly | 71 % [63, 79] | guessing: 20 % |

| objects: truth ↓, answer → | car | large vehicle | two-wheeler | pedestrian | group | background | precision |
|---|---|---|---|---|---|---|---|
| car (533) | 484 | 6 | 0 | 0 | 1 | 42 | 95 % |
| large vehicle (55) | 16 | 35 | 0 | 0 | 1 | 3 | 85 % |
| two-wheeler (46) | 11 | 0 | 27 | 0 | 0 | 8 | 100 % |
| pedestrian (154) | 0 | 0 | 0 | 103 | 17 | 34 | 91 % |
| pedestrian group (147) | 0 | 0 | 0 | 10 | 110 | 27 | 85 % |

**Its weak spots.** 11 of 46 two-wheelers were called cars. 34 of 154 pedestrians were called background. The 0.3 m/s limit of step 1 is the main cause:
8,044 of 9,964 missed pedestrian points and 37,300 of 41,395 missed group points move slower than that along the line of sight. Two-wheelers occur in only 8 of the 28 recordings, and two of those hold 61 % of their
points, hence the wide interval. Precision here counts only answers given to real objects; it does not count road users that are not there: 70,101 background points were given a class. Per point, precision is 82 % for cars, 75 % for large vehicles and 60 % for pedestrians.

**Speed.** This checks the measurements that go in, not the classifier: the dataset's Doppler speed (car motion removed) on the labelled objects against how fast the object's position changes along the line of sight (12,130 object-seconds): median difference 0.25 m/s [0.19, 0.33],
no bias (−0.01 m/s), same direction in 98.7 % of cases above 1 m/s. People 0.09, cyclists 0.18, cars 0.40, large vehicles 0.67 m/s. For large vehicles the *positions* are the poor
truth: the echoes wander along the vehicle.

## The ten boxes

| box | status |
|---|---|
| 1. Bar before results | `tests/evidence/roadusers/bar.json`, committed before any of the 28 was downloaded |
| 2. Real data, independent truth | labels drawn by people who saw camera images |
| 3. Chance levels | beside every score above |
| 4. Held-out scoring | choices made on the 130 training recordings only |
| 5. Untouched final exam, once | the 28 official validation recordings |
| 6. Counts and 95 % intervals | over whole recordings |
| 7. Velocity against truth | the input speeds, against position change |
| 8. A test that re-runs the evidence | `tests/test_roadusers.py` (training included) |
| 9. Separate check | separate check, 22 Dec 2026: every number above re-derived with separate scoring code; no leakage found; the text corrections it asked for are made |
| 10. Stated scope | next paragraph |

**Scope.** Moving road users seen by car-mounted 77 GHz radars, with the car's own motion removed, after training on recordings from the same kind of radar. **Not covered:** parked or
standing road users, other radars, animals, other regions, night and bad weather separately, and micro-Doppler classification of drones, birds and human activities
(`radarbench.microdoppler`, still beta).

**How independent is the exam?** No recording, time span or point is shared with the training set. But this is the dataset's own split, and its exam recordings were cut from the same drives: ten of the 28 begin or end within
13 s of a training recording. Scores on new roads may be lower.

**No trained model is included.** RadarScenes is licensed for non-commercial use only (CC BY-NC-SA 4.0), so a model trained on it is not shipped with an MIT-licensed library. Train
your own with `RoadUserClassifier().fit(recordings, labels)`.
