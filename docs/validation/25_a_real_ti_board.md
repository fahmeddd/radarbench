# 25. A real TI board: distance and speed

**Outcome: beta. The `ti-dca1000` reader gets range and velocity right on real files of a TI IWR6843.** One person, sitting at stated distances in seven recordings, was found within 0.15 m. Five people walking and running toward the radar had the right direction in 95.7 % of time
windows, and their Doppler speed agreed with the change in distance to 0.09 m/s.

## Why this needed a test

TI's evaluation boards with the DCA1000 capture card write bare numbers: no header, no units. The reader must know the order of the samples, receivers and chirps, and the settings must come from another file. It had been written from TI's documents and tested on files
RadarBench made itself. If both share a misunderstanding, such a test passes and real files come out wrong.

## The recordings

| | seated | walkers |
|---|---|---|
| radar | IWR6843AOP + DCA1000 | IWR6843ISK + DCA1000 |
| what | one person sits 1.0, 1.5 or 2.0 m from the radar, chest to chip | people walk or run toward the radar |
| used | 7 recordings, first 20 s | participants P02-P06, `Walking0` and `Running0` |
| source | D. Barvik and D. Hrubý, [doi 10.5281/zenodo.23762780](https://doi.org/10.5281/zenodo.23762780), CC BY 4.0 | H. Sevinç and L. Seyfi, [doi 10.5281/zenodo.25006900](https://doi.org/10.5281/zenodo.25006900), CC BY 4.0 |

The settings are read from the log that TI's mmWave Studio writes beside each capture; for the walkers they agree with the table its authors publish.

## How speed is checked without a second sensor

A radar measures distance and speed in two separate ways. Distance is the pitch of the beat tone within one chirp. Speed is how the echo's phase turns from chirp to chirp. Nothing forces the two to agree: a wrong chirp order or a swapped sign would spoil one and
not the other. So the person's distance is followed over 0.8 s, and its slope is compared with the Doppler speed. It is not an outside reference like a surveyed track, but the direction is known: everybody comes closer.

## Results

The marks were written down before the recordings were opened; the method was worked out on participant P01, who is not counted.

| Mark | Wanted | Got |
|---|---|---|
| distance of a seated person | within 0.25 m in 4 of 5 | **5 of 5** (worst 0.14 m); two more later: 1.15 and 2.02 m for 1.0 and 2.0 m |
| direction of motion | right in 95 % of windows | **95.7 %** of 70 |
| recordings that read as approaching | 9 of 10 | **10 of 10** |
| Doppler against the slope of distance | 0.25 m/s and 15 % | **0.09 m/s and 6.9 %** (median) |
| beat energy in the half of the spectrum where it belongs, no window | 95 % in every file | walkers 96.6-97.1 %; **missed** by two seated files (85.0 and 82.9 %). Not judged on the three files whose range ends at 4 m: there a person 2 m away sits on the edge between the halves (92.8-95.8 %) |
| the same with a Hann window, mark set afterwards for unopened files | 95 %, and under 70 % if read in the wrong order | **97.9-99.9 %**; wrong order 50-66 % |

The missed mark was a fault of the check. The strongest "echo" is the transmitter's own leakage at 0 m, and without a window it smears over the whole spectrum. The new mark was written before the files it is judged on were opened.

The figures were worked out a second time with separately written code that shares nothing with RadarBench's reader or detector: the same distances within 0.01 m, the right direction in 100 % of 70 windows, and 0.07 m/s (5.1 %) between the two speeds.

## Read this before you rely on it

* The seated person is taken as the *nearest* place that moves like breathing with at least a quarter of the largest such movement. The strongest place alone lies up to 0.29 m further (a wall or the chair moves in the echo too).
* One chip (IWR6843), complex samples, one transmitter at a time or all three together. Transmitters taking turns, other chips and real-valued samples are untested on real files.
* **Angles are not tested.** Nobody recorded where to the side the people were.
* Recording P06 `Running0` followed a reflection off the room, at 7 m, instead of the person. It is counted.
* The distances are the stated positions, chest to chip, of a single person; how exactly they were measured is not said, and a chest is not a point. TI boards also read a few centimetres long until calibrated.

## Repeat it

Put the files into `<RADARBENCH_DATA_DIR>/ti_iwr6843` and run `tests/test_validation_ti_board.py`, or use `radarbench.validation.ti_board` (`seated_distance`, `approach`, `score`). It takes about a minute.
