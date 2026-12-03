# How does an app name a song from 3 seconds in a noisy cafe? Audio fingerprinting, measured

The method from Wang (2003), "An Industrial-Strength Audio Search Algorithm", built from scratch in numpy: spectrogram
peaks, pairs of peaks hashed as (pitch 1, pitch 2, time gap), and a vote for the song where the most hashes agree on
one time offset. 219 Free Music Archive songs in the index. With cafe chatter (six LibriSpeech speakers + clatter) as
loud as the music, a 3-second clip finds the right song 197 times out of 219; 10 seconds, 215. Songs not in the
index never get more than 7 agreeing hashes. The same recording sped up 2% is found once in 219.

```bash
pip install numpy scipy soundfile        # and ffmpeg on the PATH
python fetch.py --out fma                # 300 clips out of the 7.7 GB fma_small zip, by HTTP range requests
curl -LO https://www.openslr.org/resources/12/test-clean.tar.gz && tar xzf test-clean.tar.gz
python experiment.py --songs fma --speech LibriSpeech/test-clean --n 220 --outside 80
python experiment.py --songs fma --speech LibriSpeech/test-clean --n 220 --outside 80 --followed 91791 --only-followed
```

Songs: Free Music Archive "fma_small" (Defferrard et al. 2017), each under its artist's Creative Commons licence
(listed in fma/tracks.json). Speech: LibriSpeech test-clean (CC BY 4.0). The followed song is "Good Old Colony Days",
Three Jolly Rogues, CC BY 3.0 US. This is our version of the 2003 method, not the app's current system. See
`FINDINGS.md`. Things to try: pitch-shift without speeding up; a phone recording through a speaker; more songs.
