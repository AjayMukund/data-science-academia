# Findings

- 200 test photos (139 dogs, 61 cats): median 99.6% of dots right, mean 97.7%. Dots the people drawing left undecided are not marked.
- 75% of the wrong dots lie in a band along the outline that covers 13% of the picture (here undecided dots count as pet).
- The white dog, samoyed_83: 500 x 375 = 187,500 dots, decided on a 44 x 33 grid = 1,452 squares, then enlarged.
- Colour can't do it: for one dot of fur, 1,442 similar dots on the dog and 8,861 in the background (within 12 per channel).
- The same dot through a growing window, by photo height: 1/16 and 1/8 background, 1/4 cat, 1/2 dog, whole photo dog.
- 82 photos, right animal at the middle dot: 1/8 height 1%, 1/4 22%, 1/2 88%, whole photo 95%.
- A failure: saint_bernard_69, where a blue furry shape close to the camera is marked as dog too (overlap 0.60).

Limits: a small window is also a small input, so part of the drop may be size. Distance, which some phones also measure, is not tested here.
