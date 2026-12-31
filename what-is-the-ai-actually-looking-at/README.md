# What is the AI actually looking at? Cover the photo, piece by piece

A grey square is moved over 49 places on a photo, and ResNet-50 is asked again each time. Cover a Saint Bernard's face and its
confidence falls from **54%** to under **1%**. Over 100 pet photos the most important spot is on the head in **72** (by luck: 35).

```bash
pip install torch torchvision pillow numpy
# Photos: Oxford-IIIT Pet Dataset, CC BY-SA 4.0, https://www.robots.ox.ac.uk/~vgg/data/pets/
curl -L -O https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz && tar xf images.tar.gz
curl -L -O https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz && tar xf annotations.tar.gz
curl -L -O https://download.pytorch.org/models/resnet50-11ad3fa6.pth
python looking.py images annotations resnet50-11ad3fa6.pth out
```

See `FINDINGS.md`. It takes a few minutes on a laptop. Try a smaller or bigger square: `P = 64` in the script.
