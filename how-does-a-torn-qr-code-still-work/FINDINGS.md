# The torn QR code (reel, 01-11) - measured 2027-01-02
Our own code, text "Data Science Academia", read by zxing-cpp; 800 random round stains per size, missing the three big corner squares.
- Strongest setting (H, 29x29): 70 blocks, **26 message, 44 spare** (2 groups of 35, 13 message each; each group can fix 11).
- Stain over **12% of squares: read 800 of 800**. 15%: 96%. 20%: 52%. **25%: 0**.
- Most basic setting (L, 25x25): stain over **10%: 0.3%** read; 3%: 98%.
- An 8x8 corner hidden (7.6% of squares): plain corner reads; any of the other three **fails**. That is our reader; some phone apps may cope.
- Worked example 3, 5 -> 7, 9, 11 is a straight line; the real code uses higher-order curves over a finite field (Reed-Solomon).
"QR Code" is a registered trademark of DENSO WAVE: say so in the captions.
