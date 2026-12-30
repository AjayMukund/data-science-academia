# Why does AI paint old photos brown? Taking the colour out of real 1911 photographs and asking for it back

Sergei Prokudin-Gorskii photographed in real colour from about 1905 to 1915, through red, green and blue filters. We
remove the colour from 29 of his photos and let a 2016 network (Zhang, Isola and Efros) guess it back. The Emir of
Bukhara's bright blue robe comes out brown: the network gives reds and oranges **38%**, greys **26%** and blues and
purples **22%**, then paints the average. That average is closer to the truth than its favourite colour in **22** of 29.

```bash
pip install torch numpy pillow
curl -LO https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth
python get_photos.py photos
python recolor.py photos colorization_release_v2-9b330a0b.pth out
python robe.py out p17
```

See `FINDINGS.md`. The photos are public domain, listed with their Wikimedia Commons pages in `sources.json`. Try: a
photo of your own. Turn it grey, and see which colours come back.
