# How fast does a new word take over? (measured 2026-12-07)

Reproduce: `python experiment.py` (numpy; fetches yearly frequencies from the Google Books Ngram Viewer, English 2019
corpus, CC BY 3.0, unsmoothed). Share of the new spelling = new / (new + old), year by year. "to-day" also matches the
middle of "day-to-day", so that phrase is subtracted from it. A logistic curve (an S) is fitted to each pair in its
window by least squares; crossing years use a 5-year running mean.

- **"to-day" -> "today"** (main example). Share of "today" by decade: 1850s 8%, 1870s 8%, **1880s 9%**, 1890s 14%,
  **1900s 25%**, **1910s 44%**, 1920s 54%, **1930s 69%**, **1940s 86%**, 1950s 92%, 1970s 97%, **1980s 99%**.
  Crossed 10% in **1887**, 50% in **1918**, 90% in **1953**: **66 years** from 10% to 90%.
  Logistic fit 1850-2000: midpoint 1920.2, 10-90 width 68.1 years, **R2 0.992**.
  **Used in the video: 20% in 1902 -> 80% in 1939: 37 years** (fit: 43.0).
- "to-morrow" -> "tomorrow" moved at the same time: midpoint 1923.5 (fit), 50% in 1931, R2 0.973.
- "week-end" -> "weekend": 50% 1952; **20% 1937 -> 80% 1965: 28 years** (fit 28.6); fit R2 0.995.
- "on-line" -> "online": 50% 1983; **20% 1976 -> 80% 2001: 25 years** (fit 27.7); fit R2 0.948 (early years are sparse).
- **Why 20% -> 80%, not 10% -> 90%** (corrected 2026-12-07, before publishing): the new spellings sit on a floor,
  probably words joined at line breaks by the scanner: "weekend" ~10% from 1905 to 1925, "online" 12-17% from 1965
  to 1977 (never below 10%). Their "10% years" (1925, 1975) were only the first years of the windows, so the earlier
  "47" and "30 years" were artefacts. From one in five to four in five: today 37, weekend 28, online 25. Both later
  switches were faster than "today"; weekend and online are close to tied (fit 28.6 vs 27.7), so the video does not
  claim each was faster than the last.

Caveats: Google Books is books, not speech, and its mix of books changes over time; OCR can split or join hyphens.
The S shape is the standard pattern for spread by imitation; these data show the shape, not the cause.
