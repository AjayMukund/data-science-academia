"""
experiment.py - how does an app name a song from 3 seconds in a noisy cafe? Audio fingerprinting, measured.

The method (Wang 2003, "An Industrial-Strength Audio Search Algorithm", the paper behind Shazam), built here from
scratch in numpy: turn the sound into a spectrogram (which pitches are loud at each moment), keep only the loudest
peaks (a "constellation"), pair each peak with a few peaks just after it, and store each pair as a hash
(pitch 1, pitch 2, time gap) -> (song, time). A query makes the same hashes; the right song is the one where many
hashes agree on ONE time offset. Loudness, EQ and noise barely move the peaks; that is why it survives a cafe.

Songs: Free Music Archive "fma_small" clips (CC licences, fetch.py). Cafe: 6 LibriSpeech test-clean speakers talking
at once (CC BY 4.0) + clatter-like noise, mixed at a set signal-to-noise ratio.

  1. 300 songs in the database. Queries: a random 1, 3, 5, 10 s piece of each, at clean, 10, 5, 0, -5 dB SNR.
  2. Followed: one song, 3 s at 0 dB: hashes made, hashes matched, the vote for the winning offset vs the runner-up.
  3. The catch: the SAME recording sped up 2% / 5% (pitch and timing shift) -> how often found?
     And songs NOT in the database: how often does it confidently name the wrong one?
Writes out/results.json.   python experiment.py --songs <fetch.py folder> --speech <LibriSpeech/test-clean>
"""
import argparse, collections, glob, json, os, random, subprocess
import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter

ap = argparse.ArgumentParser()
ap.add_argument("--songs", required=True); ap.add_argument("--speech", required=True)
ap.add_argument("--n", type=int, default=300); ap.add_argument("--outside", type=int, default=100)
ap.add_argument("--followed", type=int, default=0)   # FMA track id; default the first in the database
ap.add_argument("--only-followed", action="store_true")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
SR, WIN, HOP = 11025, 1024, 256
rng = np.random.default_rng(0); random.seed(0)


def decode(path, speed=1.0):
    af = ["-af", "asetrate=%d,aresample=%d" % (int(SR * speed), SR)] if speed != 1.0 else []
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", path, "-ac", "1", "-ar", str(SR)] + af +
                         ["-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def spectrogram(x):
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    n = 1 + (len(x) - WIN) // HOP
    fr = np.lib.stride_tricks.as_strided(x, (n, WIN), (x.strides[0] * HOP, x.strides[0])) * np.hanning(WIN)
    return 20 * np.log10(np.abs(np.fft.rfft(fr, axis=1)).T + 1e-6)   # (freq bins, frames), dB


def peaks(S, per_sec=30):
    """Local maxima (a 20-bin x 15-frame neighbourhood), the loudest ~per_sec per second kept."""
    S = S[:400]                                   # up to ~4.3 kHz
    m = (S == maximum_filter(S, size=(21, 15))) & (S > np.median(S) + 10)
    f, t = np.nonzero(m)
    keep = int(per_sec * S.shape[1] * HOP / SR) + 1
    order = np.argsort(-S[f, t])[:keep]
    f, t = f[order], t[order]
    o = np.argsort(t); return f[o], t[o]


def hashes(x):
    f, t = peaks(spectrogram(x))
    out = []
    for i in range(len(t)):
        k = 0
        for j in range(i + 1, len(t)):
            dt = t[j] - t[i]
            if dt < 1:
                continue
            if dt > 63 or k >= 5:
                break
            if abs(int(f[j]) - int(f[i])) <= 100:
                out.append(((int(f[i]), int(f[j]), int(dt)), int(t[i]))); k += 1
    return out


tracks = json.load(open(os.path.join(a.songs, "tracks.json"), encoding="utf-8"))
db_tracks, outside = tracks[:a.n], tracks[a.n:a.n + a.outside]
audio = {}
DB = collections.defaultdict(list)
for k, tr in enumerate(db_tracks):
    x = decode(os.path.join(a.songs, "audio", "%06d.mp3" % tr["id"]))
    if len(x) < SR * 12:
        continue
    audio[tr["id"]] = x
    for h, t in hashes(x):
        DB[h].append((tr["id"], t))
    if k % 50 == 49:
        print(k + 1, "songs indexed,", len(DB), "distinct hashes", flush=True)
ids = list(audio)
print(len(ids), "songs in the database")

files = glob.glob(os.path.join(a.speech, "*", "*", "*.flac"))
random.shuffle(files)


def cafe(n):
    """n samples of cafe: six people talking at once + clattery noise bursts."""
    out = np.zeros(n, np.float32)
    for f in files[:6]:
        s, sr = sf.read(f, dtype="float32")
        s = s[::max(1, sr // SR)][:n]
        out[:len(s)] += s / (np.std(s) + 1e-9)
    clat = rng.standard_normal(n).astype(np.float32) * (rng.random(n) < 0.002).astype(np.float32) * 8
    clat = np.convolve(clat, np.exp(-np.arange(300) / 40), "same").astype(np.float32)
    random.shuffle(files)
    return out + clat


def mix(x, snr):
    if snr is None:
        return x
    noise = cafe(len(x))
    noise *= np.sqrt(np.mean(x ** 2) / (np.mean(noise ** 2) + 1e-12) / 10 ** (snr / 10))
    return x + noise


def lookup(q, detail=False):
    votes = collections.Counter()
    qh = hashes(q); matched = 0
    for h, tq in qh:
        for song, tdb in DB.get(h, ()):
            votes[(song, tdb - tq)] += 1; matched += 1
    best = votes.most_common(2)
    if not best:
        return (None, 0, 0, len(qh), matched) if detail else (None, 0)
    per_song = {}
    for (s, off), c in votes.items():
        per_song[s] = max(per_song.get(s, 0), c)
    ranked = sorted(per_song.items(), key=lambda kv: -kv[1])
    second = ranked[1][1] if len(ranked) > 1 else 0
    return (ranked[0][0], ranked[0][1], second, len(qh), matched) if detail else (ranked[0][0], ranked[0][1])


def piece(x, secs):
    s = rng.integers(0, len(x) - int(secs * SR)); return x[s:s + int(secs * SR)]


R = {"songs": len(ids), "grid": {}}
for secs in (() if a.only_followed else (1, 3, 5, 10)):
    for snr in (None, 10, 5, 0, -5):
        ok = sum(lookup(mix(piece(audio[i], secs), snr))[0] == i for i in ids)
        R["grid"]["%ds_%s" % (secs, "clean" if snr is None else "%ddB" % snr)] = ok
        print(secs, "s", snr, "dB:", ok, "of", len(ids), flush=True)

# followed song
fid = a.followed or ids[0]; clean = piece(audio[fid], 3); q = mix(clean, 0)
song, top, second, made, matched = lookup(q, detail=True)
# for the video: the exact clip, its spectrogram and peaks, and the vote per time offset for the top two songs
votes = collections.Counter()
for h, tq in hashes(q):
    for s_, tdb in DB.get(h, ()):
        votes[(s_, tdb - tq)] += 1
best = {}
for (s_, off), c in votes.items():
    best[s_] = max(best.get(s_, 0), c)
top2 = sorted(best, key=lambda s_: -best[s_])[:2]
fq, tq_ = peaks(spectrogram(q)); fc, tc = peaks(spectrogram(clean))
np.savez_compressed(os.path.join(OUT, "followed_clip.npz"), clean=clean, cafe=q, spec_cafe=spectrogram(q)[:400],
                    spec_clean=spectrogram(clean)[:400], peaks_cafe=np.stack([fq, tq_]), peaks_clean=np.stack([fc, tc]),
                    top2=np.array(top2),
                    votes_win=np.array([[off, c] for (s_, off), c in votes.items() if s_ == top2[0]]),
                    votes_2nd=np.array([[off, c] for (s_, off), c in votes.items() if s_ == top2[1]]))
R["followed"] = dict(track=[t for t in db_tracks if t["id"] == fid][0], found=song == fid, votes_winner=top,
                     votes_runner_up=second, hashes_made=made, hash_hits=matched,
                     peaks_per_song_avg=float(np.mean([len(peaks(spectrogram(audio[i]))[0]) for i in ids[:20]])))

# the catch: speed changes, and songs not in the database
if a.only_followed:
    print(json.dumps(R["followed"], indent=1, ensure_ascii=False)); json.dump(R["followed"], open(os.path.join(OUT, "followed.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False); raise SystemExit
for sp in (1.02, 1.05):
    ok = 0
    for tr in db_tracks:
        if tr["id"] not in audio:
            continue
        x = decode(os.path.join(a.songs, "audio", "%06d.mp3" % tr["id"]), speed=sp)
        ok += lookup(piece(x, 5))[0] == tr["id"]
    R["speed_%d%%" % round((sp - 1) * 100)] = ok
    print("speed", sp, ok, flush=True)
tops_in = [lookup(piece(audio[i], 5))[1] for i in ids]
tops_out = []
for tr in outside:
    x = decode(os.path.join(a.songs, "audio", "%06d.mp3" % tr["id"]))
    if len(x) > SR * 6:
        tops_out.append(lookup(piece(x, 5))[1])
R["votes_in_db_median"] = float(np.median(tops_in)); R["votes_outside_max"] = int(max(tops_out))
R["votes_outside_median"] = float(np.median(tops_out)); R["outside_n"] = len(tops_out)
thr = max(tops_out) + 1
R["threshold"] = thr; R["in_db_over_threshold"] = int(sum(v >= thr for v in tops_in))
json.dump(R, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))
