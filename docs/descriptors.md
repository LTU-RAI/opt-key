# Descriptors

## Supported descriptors

| descriptor | handler | notes |
|---|---|---|
| [OverlapTransformer](https://github.com/haomo-ai/OverlapTransformer) | [OT_Handler.py](../optkey_utils/OT_Handler.py) | needs pretrained weights |
| [Scan Context](https://github.com/gisbi-kim/scancontext) | [SC_Handler.py](../optkey_utils/SC_Handler.py) | geometric, no training |
| [InLiER](https://github.com/LTU-RAI/InLiER) | [InLiER_Handler.py](../optkey_utils/InLiER_Handler.py) | learning-free, needs Python ≥ 3.10 and InLiER ≥ 1.2 |

For OverlapTransformer and Scan Context, install the descriptor's dependencies in `optkey_utils/descriptors/` following the original repository's instructions. Then set the descriptor and, for OverlapTransformer, the weights path in your config file (see [Evaluation](evaluation.md#configuration)).

## InLiER

Install the package instead, v1.2 or newer:

```bash
pip install -e /path/to/InLiER
```

Optionally, point `inlier_config` in your config file to an InLiER config YAML. InLiER's defaults are used otherwise.

The compact MINT descriptor is used for keyframe sampling (MSA), with MINT's histogram intersection as MSA's redundancy similarity. Place recognition runs the full InLiER pipeline (MINT, then BEAM, then verification).

> **Note:** InLiER runs on single scans here, not on accumulated submaps as in the original InLiER evaluation.

## Your own descriptor

1. Create a handler class extending [DescriptorHandler.py](../optkey_utils/DescriptorHandler.py), for example `MyDescriptor_Handler.py`.
2. Implement these methods:
   - `get_descriptor(scan: np.ndarray) -> np.ndarray` extracts the descriptor of a single scan.
   - `find_best_candidate(query_descriptor, map_descriptors) -> Tuple[float, int]` computes the similarity and returns `(score, best_match_index)`.
3. Add the handler to `init_descriptor_handler()` in your example script.
4. Update the config file with your descriptor's name.

[OT_Handler.py](../optkey_utils/OT_Handler.py) and [SC_Handler.py](../optkey_utils/SC_Handler.py) are reference implementations.
