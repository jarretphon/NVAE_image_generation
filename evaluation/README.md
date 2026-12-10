# Evaluating the SYSU-Shape checkpoints

The sweep loads the team's best validation checkpoints, recalibrates batch normalization at each latent temperature, saves individual PNG draws and compares them with the matching 155 test images. All commands below run from the repository root.

## Rivanna quick start

The shared evaluation environment and all eight checkpoints are already installed. Submit the verified GPU pipeline from the login node.

```sh
cd /standard/mlia/MLIA-NVAE-2026/NVAE_image_generation
sbatch evaluation/rivanna.slurm
```

This generates and scores 1,000 images for large_edge_aug at T=0.7. Each job saves separate outputs. See [Rivanna verification](#rivanna-verification) below for the completed run, paths and inspection commands.

## Local setup and full sweep

Use Python 3.9–3.12 and the evaluation-specific requirements. Training has a separate environment.

```sh
python3 -m venv .venv-eval
source .venv-eval/bin/activate
python -m pip install -r evaluation/requirements.txt
python evaluation/references.py --output evaluation/results/references
```

Set the two input directories to the locations of the shared checkpoints. They may be combined in one directory, in which case pass that directory once after `--checkpoints`. The first metric run downloads torch-fidelity's official Inception-v3 weights. For offline use, pass `--weights /path/to/weights-inception-2015-12-05-6726825d.pth`.

```sh
checkpoints="$HOME/Downloads/drive-download-20261208T175355Z-1-001"
augmented="$HOME/Downloads"
python evaluation/sweep.py --checkpoints "$checkpoints" "$augmented" \
    --runs large_edge_aug large_edge --cache-dir /tmp/nvae-reference-features
```

Omit `--runs` for the full eight-checkpoint sweep. Defaults are 1,000 images per setting, four temperatures (0.6, 0.7, 0.8 and 1.0), 500 BN updates of 16 draws, and 16 images per sampling batch. The sampler uses the GPU when available (CUDA, then Apple MPS) and otherwise runs on CPU. Scoring defaults to CPU. For a CUDA GPU use `--device cuda --metric-device cuda`. Pass `--stage sample` or `--stage score` to run the stages separately. Use a separate `--results` location for experiments with different settings, and export references there first. Each completed run includes its checkpoint digest, device, settings and exact PNG count.

## Reference check and summaries

```sh
ref=evaluation/results/references/edge/64x64
python evaluation/metrics.py --samples "$ref/val" --reference "$ref/test" \
    --expected-count 154 --output evaluation/results/sanity/edge_64.json
python evaluation/summarize.py --runs evaluation/results/runs \
    --output evaluation/results/summary
```

To refresh the generated report table and figures, run `python evaluation/update_report.py` with `pdflatex` installed. It preserves authored text and rebuilds the report PDF.

Metric JSONs live alongside each run's sampling manifest. They record reference and generated image digests and the metric protocol. KID in JSON and CSV is unscaled. The report multiplies KID by 1,000 for readability. KID variability is the standard deviation across 100 subsets of size 100, and IS variability is the standard deviation across 10 splits. The summary grid uses the first 20 draws at T=0.7. The crop-comparison grid uses the first 10 draws from each matched model at that temperature.

## Demonstrating inference

Use a new output directory for each demonstration. This command keeps the
reported BN settings and draws 20 images.

```sh
python evaluation/sample.py --checkpoint /path/to/sysu64_large_edge_aug_best.pt \
    --out /tmp/nvae-demo-new --temperature 0.7 --bn-iters 500 --count 20
```

The report scores use the completed 1,000-image sets. Category analysis can
read individual PNGs in evaluation/results/runs/<run>/t<temperature>/images/.
Keep the run, temperature and image filename with every predicted label.
For nearest-neighbor analysis, recover train indices using
preprocessing.split.split_dataset(root, seed=42).

## Sampling conventions

The evaluation sampler uses latent temperature T and draws pixels with the
decoder's default temperature of 1.0, matching NVAE/evaluate.py. The training
grid utility also offers decoder means and uses T for decoder samples.
Those grids can therefore differ from the images scored here.

The reported run used float32 on Apple MPS for sampling and CPU for metrics.
A complete CUDA sampling/scoring run has also passed on Rivanna, as documented below.

## Rivanna verification

The completed report results used Apple MPS for sampling and CPU for scoring.
On December 9, 2026, Rivanna job 24212683 completed the CUDA sampling/scoring
pipeline successfully with exit code 0:0 in 2 minutes 49 seconds, using an
NVIDIA GeForce RTX 2080 Ti. The run generated 1,000 images from large_edge_aug
at T=0.7 after 500 BN updates, then computed FID, KID and IS against the
matching 155 test images. It uses the team's existing
mlia account and GPU partitions from training/sample_run.slurm. Confirm those
settings with the team if your account has different allocation access.

The shared repository is
/standard/mlia/MLIA-NVAE-2026/NVAE_image_generation.
The eight checkpoint files are in
/standard/mlia/MLIA-NVAE-2026/checkpoints/.
The ready evaluation environment is in the shared team folder so teammates and
graders can use the same installation. For rebuilding, the setup script creates Python 3.11
at /standard/mlia/MLIA-NVAE-2026/envs/nvae-eval and downloads verified Inception
weights into the shared assets folder.

Only if the shared environment needs rebuilding, run the following on the login node
with write access to the environment and assets directories. Normal evaluation
uses the quick-start submission above.

```sh
cd /standard/mlia/MLIA-NVAE-2026/NVAE_image_generation
bash evaluation/setup_rivanna.sh
```

This setup reproduces the shared layout used for the verification.
The setup script restores read/execute access through the existing shared ACL
and gives the team-folder owner read/execute access to the new environment.
Setup can take several minutes. Run it on the login node before submitting
the GPU job.
The job defaults to the augmented checkpoint at T=0.7. TEAM_ROOT, CHECKPOINT,
PYTHON, WEIGHTS and RESULTS can be overridden through exported environment
variables when necessary.

Each job uses its own directory under evaluation/rivanna-results/ and saves
source file checksums, environment, log, 1,000 PNGs, manifest and metric JSON.
Successful completion requires Slurm state COMPLETED with exit code 0:0
and a finite run/metrics.json with 1,000 samples and 155 references.
The script writes its log directly to job.log. CUDA and MPS draws can differ even with the
same seed, so a CUDA run supplies platform-validation results of its own.


### Completed verification outputs

The shared output folder is—

    /standard/mlia/MLIA-NVAE-2026/NVAE_image_generation/evaluation/rivanna-results/24212683/

It contains run/images/ (1,000 PNGs), run/manifest.json, run/metrics.json,
references/, environment.txt, source_files.sha256 and job.log. The environment
uses Python 3.11.18, torch 2.8.0+cu126, torchvision 0.23.0+cu126,
torch-fidelity 0.4.0, numpy 2.0.2, scipy 1.13.1 and scikit-learn 1.6.1.
Setup logs are at /standard/mlia/MLIA-NVAE-2026/verification/setup.log.

The CUDA verification gave FID 168.02447, raw KID 0.07291660 ± 0.00557333,
and IS 3.89383 ± 0.27776. These are the scores from the new CUDA-generated
sample set. The report table documents the original MPS/CPU sweep.
A compact execution record is saved in results/rivanna_verification.json.

To inspect the successful job and its scores—

```sh
cd /standard/mlia/MLIA-NVAE-2026/NVAE_image_generation
sacct -j 24212683 --format=JobID,State,Elapsed,ExitCode
cat evaluation/rivanna-results/24212683/run/metrics.json
```

For the oral demo, activate the same shared Python by its full path—

```sh
/standard/mlia/MLIA-NVAE-2026/envs/nvae-eval/bin/python evaluation/sample.py \
  --checkpoint /standard/mlia/MLIA-NVAE-2026/checkpoints/sysu64_large_edge_aug_best.pt \
  --out /path/to/a/new/demo-output --temperature 0.7 --count 20 \
  --seed 42 --device cuda --bn-iters 500 --bn-batch-size 16
```

Run CUDA commands inside an allocated GPU session or through the Slurm script.
The job script's partition list follows the team's existing training scripts.
