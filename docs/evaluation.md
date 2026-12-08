# Evaluation

`examples/pr_example.py` evaluates keyframe sampling methods by precision-recall in place recognition.

## Configuration

Update a config file in `config/` with your dataset and descriptor paths. There is a template for each dataset: `kitti_pr_config.yaml`, `apollo_pr_config.yaml`, `mulran_pr_config.yaml` and `newercollege_pr_config.yaml`, plus the default `pr_config.yaml`.

## Running

```bash
python3 examples/pr_example.py                                   # the default config
python3 examples/pr_example.py --config /path/to/config.yaml
```

## Sampling methods

Choose the methods to evaluate in your config file:

```yaml
method: ['fixed_0', 'fixed_1', 'fixed_2', 'spaciousness', 'entropy', 'optimized']
```

- `fixed_X`: a fixed distance threshold of X metres.
- `entropy`: entropy-based sampling.
- `spaciousness`: spaciousness-based sampling.
- `optimized`: MSA.

## Results

When the run finishes, the results print to the console and save as a plot in the configured output directory (`results/` by default). KITTI 00 with OverlapTransformer:

<p align="center">
  <img src="../results/pr_curve_SemanticKitti_00_ot.png" alt="Precision-recall on KITTI 00" width="75%"/>
</p>

## Live view

Watch MSA sample keyframes as it runs (the `optimized` method only):

```bash
python3 examples/pr_example.py --live
```

<p align="center">
  <img src="../figures/kitti_00_msa_example.gif" alt="MSA sampling keyframes live on KITTI 00" width="75%"/>
</p>

- **Space bar**: pause or resume.
- **Right arrow**: step forward one frame.

Running without the live view is much faster for batch evaluation.
