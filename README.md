# PA²Perturb

**Prompt-Activated Amplified Perturbation against Unauthorized Topological Dataset Usage**

This supplementary code implements graph dataset ownership verification. A frozen surrogate selects high-entropy nodes and guides the construction of cue-sensitive imperceptible subgraphs (CIS). The owner releases the protected graph and keeps the prompts private. During verification, the owner compares predictions from a local reference and a suspected model on the same prompted input.

## Setup and offline checks

Use Python 3.10 in a fresh environment. Run the following commands from the directory containing this README. If a platform-specific PyTorch build is required, install the appropriate build of PyTorch 2.4.1 first.

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python run_experiments.py --grid main --methods ours --datasets Cora --models GCN --attacks none --seeds 0 --dry-run
```

The tests use fixed inputs and mocked data sources. The final command lists the requested configuration. Neither check downloads datasets or trains models. For the full set of options, use `python experiment.py --help` and `python run_experiments.py --help`.

## Running the code

The following commands train models. A single configuration can require many separate model fits. CUDA is used when available. With `experiment.py` or `ours.py`, use `--device_id` to select a GPU or `--no-cuda` to use the CPU.

Run the node-level method on Cora and print its metrics.

```bash
python ours.py --dataset Cora --model GCN --seed 0
```

Run a single configuration with a saved record. The examples cover a defense, a baseline, cross-architecture transfer and a component control.

```bash
python experiment.py --method ours --dataset Cora --attack rigbd --seed 0
python experiment.py --method gprompt-g --dataset Cora --model GCN --seed 0
python experiment.py --method transfer --dataset Cora --surrogate_model GAT --suspect_model GIN
python experiment.py --method control --control prompt-only --dataset Citeseer
```

Use the batch runner to repeat selected configurations. The command below runs PA²Perturb on Cora with GCN, no defense and all five default seeds. Add `--dry-run` to preview configurations before starting.

```bash
python run_experiments.py --grid main --methods ours --datasets Cora --models GCN --attacks none --resume
```

### Experiment groups

| Value of `--grid` | Scope |
|---|---|
| `main` | Node classification on the six main datasets with four encoders and four defense settings |
| `extended`, `matched` | Additional prompt and watermark baselines, or calibration at a target 5% false positive rate |
| `large`, `robustness` | Large and heterophilous graphs, pruning ratios and fine-tuning |
| `criterion`, `ablation`, `validity` | Decision criteria, component controls, R/E/P variants and four model populations |
| `induced`, `native` | Induced link and graph tasks, or native OGB tasks |
| `transfer`, `crosstask` | Ordered encoder pairs and directed transfers among node, link and graph tasks |
| `budget`, `sensitivity`, `cost` | Target budgets, parameter sweeps and timing |

Filter a group with `--datasets`, `--models`, `--methods`, `--attacks` and `--seeds`. The batch runner uses `GraphSage` for GraphSAGE. The defense choices are `none`, `prune`, `od`, `rigbd` and, in the robustness group, `finetune`.

The main baselines are `sba-samp`, `sba-gen`, `gta`, `ugba`, `dpgba`, `spear`, `gnnfingers`, `graphguard` and `gprompt-g`. Additional comparisons use `gpl-gspf`, `gpl-gmp`, `gpl-prog`, `gpl-uniprompt`, `uhfbw`, `nfard`, `pbbw`, `dw` and `patfinger`. These are local adaptations with shared downstream training and evaluation routines. Method-specific choices are documented in [baselines](baselines/).

### Downstream tasks

```bash
python experiment.py --method ours --dataset Cora --task link
python experiment.py --method crosstask --dataset Cora --source_task graph --target_task link
python experiment.py --method task-link --link_dataset ogbl-collab
python experiment.py --method task-graph --graph_dataset ogbg-ppa
```

## Datasets

PyTorch Geometric (PyG) and OGB download missing datasets on first use. The package contains source code only. Cache paths are relative to the working directory.

| Dataset name | Source and cache | Split used by default |
|---|---|---|
| Cora, Citeseer, PubMed | PyG Planetoid under `data/Planetoid/` | Random 60/20/20 |
| Flickr | PyG Flickr under `data/Flickr/` | Random 60/20/20 |
| Cora-P, Cora-F | Disjoint union of Cora with PubMed or Flickr under `data/Mixed/` | Random 60/20/20 after merging |
| RomanEmpire, AmazonRatings | PyG HeterophilousGraphDataset under `data/Hetero/` | First official split |
| ogbn-arxiv | OGB under `data/ogb/` | Official split with undirected message passing |
| Reddit | Sparse PyG Reddit2 under `data/Reddit2/` | Official masks |
| ogbl-collab, ogbg-ppa | OGB under `data/ogb/` | Official temporal and species splits, respectively |

For a local Reddit2 installation, place `adj_full.npz`, `feats.npy`, `class_map.json` and `role.json` in `data/Reddit2/raw/`. The optional [converter](convert_reddit.py) accepts a matching sparse GraphSAGE export. Run `python convert_reddit.py --help` for paths and options.

## Protocol and outputs

- **Protection.** The default setting selects 200 hard nodes from the unlabeled pool and uses two-hop regions with cosine similarity at least 0.7 and relative degree difference at most 0.3. Each region receives three CIS nodes by default. Both prompt rows start from group means. The two loss weights are 10.
- **Optimization.** The default encoder uses two layers of width 256. Downstream models train for 200 epochs with Adam at 0.003 and weight decay 0.0005. Each outer iteration uses ten prompt steps at 0.0001 and one CIS step at 0.001, up to 200 iterations. Set `--convergence_tol 0` to use the full limit.
- **Calibration.** The default agreement threshold is the 90th percentile from 20 independent clean calibration models. A positive decision requires agreement at least as high as this threshold and a permutation p-value above 0.05. The default Gaussian bandwidth is 1, the permutation count is 1,000 and the verification amplification factor is 2.
- **Evaluation.** The batch runner uses seeds 0 through 4. Per seed, the default benchmark evaluates ten protected and ten clean models, with 100 trials per model. Each trial samples 80% of the targets without replacement. Use `--n_positive 1 --n_clean 1 --n_trials 1` for one complete query set per model. Calibration stays separate.
- **Metrics.** VSR and FPR measure positive decisions among protected and clean models, respectively. CAR measures unprompted accuracy on the full original test set. Native tasks report Hits@50 or graph accuracy.

`experiment.py` and `run_experiments.py` append new records to `results/paper.jsonl`. The batch runner summarizes distinct seeds in `results/paper_summary.csv`. Rates are fractions. Use `python run_experiments.py --aggregate-only` to rebuild the summary after generating records. The single-run scripts write logs under `logs/`.

## Implementation map

| File | Responsibility |
|---|---|
| [pipeline.py](pipeline.py), [cis.py](cis.py), [prompt_graph](prompt_graph/) | Target selection, alternating optimization, release and black-box audit |
| [model](model/), [node_models.py](node_models.py), [sampling.py](sampling.py) | Encoders, training, sampling and query construction |
| [verification.py](verification.py), [attacks.py](attacks.py) | Calibration, permutation tests, model populations and defenses |
| [protocol_config.py](protocol_config.py), [run_experiments.py](run_experiments.py) | Shared defaults and benchmark configurations |
| [experiments](experiments/), [tests](tests/) | Task adaptations, controls and protocol checks |
