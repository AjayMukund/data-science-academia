# How does a phone know what to blur? Finding the pet in the photo

A small, already trained network (DeepLabV3 with MobileNetV3) marks the pet in 200 photos, checked against outlines drawn
by people. The median photo has **99.6%** of its dots right, and **75%** of the mistakes sit in the **13%** of the picture
along the outline. Shown only a small square around one dot it names the right animal **1%** of the time; shown the whole
photo, **95%** (82 photos).

```bash
pip install torch torchvision numpy scipy pillow
# Oxford-IIIT Pet Dataset: images.tar.gz and annotations.tar.gz from https://www.robots.ox.ac.uk/~vgg/data/pets/
python segment.py images.tar.gz annotations.tar.gz out 200
python window.py out annotations.tar.gz
```

See `FINDINGS.md`. The photos are not stored here: Parkhi, Vedaldi, Zisserman and Jawahar, "Cats and Dogs" (2012),
CC BY-SA 4.0. This is not the network inside any particular phone. Try: people instead of pets, or a bigger network.
