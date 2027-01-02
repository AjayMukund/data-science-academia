# How does a torn QR code still work?

The numbers behind the Data Science Academia video. We make a code, drop 800 random stains of each size on it, and read it back with an ordinary open-source reader; then we hide each corner in turn.

```bash
pip install numpy segno zxing-cpp
python experiment.py
```

See `FINDINGS.md`. QR Code is a registered trademark of DENSO WAVE INCORPORATED.
