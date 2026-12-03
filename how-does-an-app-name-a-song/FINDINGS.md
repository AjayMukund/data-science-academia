# How does an app name a song from 3 seconds in a noisy cafe? Audio fingerprinting — measured (2026-11-25)

**Method:** Wang (2003), "An Industrial-Strength Audio Search Algorithm" (the paper behind Shazam), built from scratch
in numpy (`experiment.py`): spectrogram (11,025 Hz, 1,024-sample windows) → local peaks, ~30 a second → each peak paired
with up to 5 peaks just after it → hash (pitch 1, pitch 2, gap) → (song, time). A query wins for the song with the
most hashes agreeing on ONE time offset.
**Songs:** 219 clips of 30 s from the Free Music Archive "fma_small" set (Defferrard et al. 2017, each under its
artist's CC licence; `fetch.py`, kept outside the project). 80 more held out as "not in the database".
**Cafe:** 6 LibriSpeech test-clean speakers talking at once (CC BY 4.0) + clattery noise bursts.
**SNR:** music vs cafe loudness; 0 dB = the cafe as loud as the music; -5 dB = louder than the music.

## The followed song: "Good Old Colony Days", Three Jolly Rogues (CC BY 3.0 US, FMA 91791)
- 3 s in the cafe at 0 dB: **402 hashes made**, 560 hits in the index (most from noise or chance), **22 agreeing on one
  moment of the right song; the next-best song 2**. Found.
- A 30-second song averages **854 peaks**. 200 songs = 526,258 distinct hashes ("over half a million").

## Found, of 219 songs
| clip | clean | cafe quieter (10 dB) | 5 dB | as loud (0 dB) | louder (-5 dB) |
|---|---|---|---|---|---|
| 1 s | 216 | 211 | 196 | 161 | 107 |
| 3 s | 218 | 216 | 212 | **197 (9 in 10)** | 145 |
| 5 s | 218 | 218 | 216 | 210 | 176 |
| 10 s | 218 | 217 | 218 | **215** | 199 |

## Songs it doesn't know (80, 5 s clean)
- Best wrong guess: **at most 7** agreeing hashes (median 3). A real match (5 s clean): median **260**. A bar at 8
  rejects all 80 strangers and keeps 218 of 219 real songs: it can say "no match".

## The catch: the same recording, sped up
- **2% faster** (pitch and tempo, 5 s clean): **1 of 219** found. 5% faster: 0. Every peak moves up and closer
  together; every hash breaks. It knows this exact recording, not the tune.

## Cautions
- Our from-scratch version of the 2003 method on 219 songs; the real app's database is millions of songs and its
  methods have moved on (it may cope with small speed changes). Say "this method", not "Shazam".
- Not tried: humming or a live cover (no recordings); the speed test is the measured stand-in. Don't claim humming
  results.
- Music in the video: only CC BY tracks (credit in the description); "Good Old Colony Days" is CC BY 3.0.
