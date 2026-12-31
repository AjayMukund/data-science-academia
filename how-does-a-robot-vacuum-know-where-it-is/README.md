# How does a robot vacuum know where it is? Thousands of guesses

A simulated robot has a map and measures the distance to the wall in four directions. It keeps 12,000 guesses about where it
might be and lets the walls rule them out (a particle filter). It finds itself in **99 of 100** runs, usually in **8 moves**.

```bash
pip install numpy
python vacuum.py
```

See `FINDINGS.md`. This is our own simulation, not a real vacuum. Try drawing your own flat: edit `PLAN` in the script.
