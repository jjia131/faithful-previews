# Experimental coverage

| Paper experiment | Entry point | Included |
|---|---|---|
| Oracle initial-noise reconstruction | `experiments.noise --experiment oracle` | Church, CelebA-HQ, and Bedroom backbones; three-step sampler and per-image oracle optimization |
| Learned input correction | `experiments.noise --experiment input` | Original corrector formats, paired reconstruction, raw DDIM and DPM++ |
| Transfer across sampling budgets | Same command with `--steps 3 4 6 8` | Fixed corrector, power rescaling, no retraining |
| SD1.5 / SDXL trajectory reconstruction | `experiments.sd` | Supplied trajectory checkpoint, raw DDIM, full-step references |
| FLUX.1-dev preview and selection | `experiments.flux` | Four-step correction, raw Euler, optional released distilled LoRA |
| Candidate ranking and selected-image quality | `experiments.ranking` | PickScore and optional ImageReward, shared candidate pools |

The supplied SD implementation is retained, including its teacher-cache generators,
training code, DDIM/DPM baseline scripts, and cached evaluations. The new entry
points allow evaluation on a small or custom prompt list. They do not invoke any
external baseline training.

The minimal release does not cover all appendix controls, FLUX oracle optimization,
text-to-image input-corrector training, LD3/ConSolver retraining, probe training,
agent-based evaluation, or every preference metric. It supports the principal
reconstruction and preview-selection workflow rather than reproducing every table.

## Numerical conventions

**Unconditional models.** FP32, TF32 disabled. Each Gaussian noise tensor is
generated independently on CPU. Teacher and student share the same original
noise; only the corrected student receives an adjusted input. The three-step
student uses `[666,333,0]`, deterministic DDIM, clipped predicted clean images,
and recomputed epsilon after clipping. The teacher uses 20 steps with offset 1
and NumPy FP64 alpha accumulation followed by FP32 conversion. The raw four-step
grid is `[751,501,251,1]`.

Oracle optimization uses 200 Adam updates, cosine learning-rate decay to 1%, and
the best target-MSE iterate for each image. The default initial learning rate
is 0.03. The teacher image is available only in this diagnostic;
the optimization cost is additional to the final three-step forward pass.

Learned input correction predicts a residual and restores the original noise
norm. For K steps the residual is scaled by `(3/K)^p`, with configurable p.
The corrector is not retrained or optimized against evaluation targets. The
four-step DPM++ baseline uses order 2, midpoint, linspace timesteps, lower-order
final updates, and final sigma zero. Report its denoiser calls separately from
the corrector's forward pass; these networks need not have equal execution cost.

**SD1.5 / SDXL.** The new prompt-file evaluator uses the supplied teacher-generation
and checkpoint-inference functions: 512 / 1,024 resolution, 60 teacher steps,
checkpoint-defined three-step grids, empty negative prompt, and one CFG value
per run. SD1.5 teacher generation uses FP32; SDXL teacher generation uses FP16.
Students use the original SD1.5 FP32 / SDXL BF16-backbone implementation, and VAE
decoding uses BF16. Noise is generated on the selected device. The original
multiseed cache additionally rounds stored noise to FP16; use the retained cache
evaluators to match those existing artifacts exactly. The new evaluator records
its seed rule and is not a substitute for the exact paper prompt/seed manifest.

**FLUX.1-dev.** Four independently trained rank-64 trajectory adapters; four
native shifted Euler steps versus a 28-step reference. Guidance embeddings are
1.0 for the student/raw preview and 3.5 for the reference; true CFG is 1.0.
The default image resolution is 512 and text length is 256. Noise is generated
on CPU in unpacked latent coordinates and then packed. The teacher preserves
native BF16 Euler arithmetic. The trained student uses FP32 states and adapter
weights with a BF16 frozen backbone, matching its training implementation.
The optional distilled model uses native Euler and a separately specified
guidance value. No released LoRA is trained or modified by the evaluator.

**Metrics.** MSE/PSNR are calculated on continuous tensors before saving PNGs;
PSNR is computed per image and then averaged. Pixel/SD images are normalized and
clamped to [0,1]. FLUX reconstruction uses the original continuous decoded RGB
convention without clamping. PNGs are clipped and quantized for preference
scoring. Optional pixel metrics are LPIPS-VGG and Gaussian-window SSIM; SD uses
the retained PyIQA metrics. Different metric conventions should not be pooled.

**Selection.** For each prompt and each metric, maximize the preview score and
evaluate the paired original full-step image. Regret is the best teacher score
minus the selected teacher score. Correlations are computed within prompts and
then averaged. Constant-score pools have undefined Spearman correlation and are
reported as null with a valid-pool count; ties select the first candidate in
candidate-index order. All compared methods must use identical candidate pools.
The report also gives the expected random-selection score and full best-of-K
oracle. The same saved images can be rescored without retraining.

The deployment workflow restarts the selected full-step sampler from its original
noise. For eight FLUX candidates: `8*4+28=60` NFE; exhaustive best-of-eight:
`8*28=224`. Decoding/scoring and offline evaluation cost are excluded from these
deployment counts. Offline evaluation intentionally renders all teacher images
to compute ranking and oracle statistics. No wall-clock speedup is inferred.
