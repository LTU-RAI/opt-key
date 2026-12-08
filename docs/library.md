# Library API

## `RMIP_Online`

MSA runs online: give it every candidate, and it returns the ones it accepts as keyframes.

```python
from optkey import RMIP_Online

msa = RMIP_Online(window_size=10, alpha=1.0, beta=1.0, seed=0)
for index, (pose, descriptor) in enumerate(stream):   # 4x4 pose, descriptor vector or matrix
    accepted = msa.update(index, pose, descriptor)     # indices accepted on this call
```

`update(index, pose, descriptor)` returns the indices accepted on that call, in order, and keeps the time the call took in `msa.ms` (milliseconds).

### Parameters

| parameter | default | what it does |
|---|---|---|
| `window_size` | `10` | candidates in the sliding window |
| `alpha`, `beta` | `1.0`, `1.0` | the constants of MSA's objective, `(alpha + RMT) / (beta + IPT)` |
| `delta_min`, `delta_max` | `1.0`, `5.0` | distance bounds between poses, in metres |
| `n_neighbours` | `0` | above 0, adapts the distance bounds to the local pose density |
| `seed` | `0` | seeds the instance's own RNG, so several samplers in one process do not share numpy's global stream |
| `similarity` | `None` | replaces the redundancy term's similarity (below) |
| `verbose` | `False` | prints what the sampler does |

### Custom similarity

`similarity=f` replaces the redundancy term's `1 / (1 + L2)` with `f(q, d)`, computed row by row on the descriptors. For example, the InLiER example uses MINT's histogram intersection.

### Scores of each optimization

After each optimization, `msa.last_scores` holds `(subsets, rmt, ipt, objective)`:

- `subsets` are the subsets it scored, as window positions.
- `rmt` and `ipt` are the redundancy and information terms, min-max normalised as compared.
- `last_scores` is `None` when no subset passed the bounds and the sampler fell back.

## Baselines

The samplers the paper compares MSA against are in `optkey.baselines`:

- `FixedDistanceOnline`: a new keyframe every fixed distance.
- `EntropyOnline`: entropy-based sampling.
- `SpaciousnessOnline`: spaciousness-based sampling.

Each also has an offline version, without the `Online` suffix.
