# Input correction

`core.py` implements the frozen pixel DDIM sampler, norm-projected input correction,
checkpoint loading, and oracle noise optimization. The corrector modules preserve
the original checkpoint parameter names.

Run `python -m experiments.noise --help` from the repository root. See the root
README for oracle, reconstruction, and cross-step examples.

## Released checkpoints

Download [celeba.pt](https://drive.google.com/file/d/1lmEx0RqtAreix8_wz4s3cf5M5yqc9sDI/view?usp=sharing)
and [bedroom_to_celeba.pt](https://drive.google.com/file/d/1GcJuc-20WUACjLDmFCVDd2wi8fqsvW4i/view?usp=sharing)
into `checkpoints/`. Run from the repository root:

```bash
python -m experiments.noise --experiment input --dataset celebahq \
  --model google/ddpm-ema-celebahq-256 --checkpoint checkpoints/celeba.pt \
  --steps 3 --output outputs/input_celeba
python -m experiments.noise --experiment input --dataset celebahq \
  --model google/ddpm-ema-celebahq-256 --checkpoint checkpoints/bedroom_to_celeba.pt \
  --corrector resunet --steps 3 --output outputs/bedroom_to_celeba
```

Both experiments use the CelebA-HQ base model. The transferred corrector was
trained through a Bedroom backbone using CelebA teacher targets. These files
contain corrector weights only; the base model is loaded separately.
