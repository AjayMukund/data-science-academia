# Why does the AI see a toaster where there's a puppy? Adversarial examples, measured

CLIP (openai/clip-vit-base-patch32, on a laptop CPU) calls a Shiba Inu puppy (Oxford-IIIT Pet, shiba_inu_76) a Shiba
Inu at 99.8%. Move every colour value of the 224 x 224 photo it sees by at most 2 of 255, each in the direction that
raises "a photo of a toaster", round back to whole values, and it says toaster at 100.0%. On 200 photos it gets
right: an aimed change of 1 level fools it on all 200; at 2 levels 193 become toasters; random +-2 noise flips 1.
Re-saving as JPEG undoes 10 of the 200 attacks, a slight blur 7, shrinking and regrowing 41 (and costs 16 honest photos).

```bash
pip install torch==2.5.1 transformers==4.46.3 numpy pillow
curl -LO https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz
curl -LO https://thor.robots.ox.ac.uk/datasets/pets/annotations.tar.gz
mkdir -p pets && tar xzf images.tar.gz -C pets && tar xzf annotations.tar.gz -C pets
python experiment.py --model openai/clip-vit-base-patch32 --data pets     # about 90 minutes on CPU
```

Model: openai/clip-vit-base-patch32 (MIT). Photos: Oxford-IIIT Pet (Parkhi et al. 2012, CC BY-SA 4.0). See
`FINDINGS.md`, including what this does not show (white-box attacks, not aimed around the defences). Things to try:
more steps; other targets than "toaster"; an attack that knows about the JPEG step.
