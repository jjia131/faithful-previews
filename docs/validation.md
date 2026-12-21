# Packaging validation

- 27 CPU tests passed: 14 evaluation/backend tests, 5 SD1.5 tests, and 8 SDXL tests.
- The CLI smoke test constructs a tiny local Diffusers model, reloads an input
  checkpoint, and runs both oracle and cross-step input evaluation end to end.
- Miniature real FLUX modules verify native BF16 teacher parity, latent packing,
  adapter restoration, and loading a released-format LoRA.
- The CelebA-HQ and Bedroom-to-CelebA input checkpoints passed strict loading. The selected
  FLUX checkpoint matched all 2,128 named adapter tensors and shapes against a
  full-size architecture instantiated without allocating its base weights.
- All four new CLI help commands, Python compilation, local Markdown links,
  and the source anonymity scan passed.

Test environment: Python 3.12, PyTorch 2.6.0, Torchvision 0.21.0, Diffusers 0.38.0,
Transformers 4.57.3, PEFT 0.19.1, NumPy 2.1.3, and SciPy 1.15.2.

Full-size GPU inference, model downloads, and learned preference scorers were
not rerun during packaging. The CPU checks do not establish reproduction of
the paper's reported scores.
