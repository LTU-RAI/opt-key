<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/logo_dark.svg">
  <img src="figures/logo_light.svg" alt="opt-key: Minimal Subset Approach for Informed Keyframe Sampling">
</picture>

### A Minimal Subset Approach for Informed Keyframe Sampling in Large-Scale SLAM

[![arXiv](https://img.shields.io/badge/Arxiv-2501.01791-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2501.01791)
[![DOI:10.1109/LRA.2025.3636035](https://img.shields.io/badge/IEEE-10.1109/LRA.2025.3636035-00629B.svg)](https://doi.org/10.1109/LRA.2025.3636035)
<a href="https://www.youtube.com/watch?v=70CcaRCL-7g"><img src="https://badges.aleen42.com/src/youtube.svg" alt="YouTube" /></a>
![Python](https://img.shields.io/badge/Python-3670A0?logo=python&logoColor=ffdd54)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)
![Linux](https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black)

[**Nikolaos Stathoulopoulos**](https://github.com/nstathou) · [**Christoforos Kanellakis**](https://github.com/christoforoskanel) · [**George Nikolakopoulos**](https://github.com/geonikolak)

</div>

<p align="center">
  <img src="figures/kitti_00_msa_example.gif" alt="MSA sampling keyframes live on KITTI 00" width="75%"/>
</p>

## 💡 Introduction

Loop closure detection gets expensive in large-scale missions: every stored frame is a candidate that has to be retrieved, verified and added to the pose graph. Keyframe sampling decides which frames are stored, and so bridges the SLAM front-end and back-end.

**MSA** (**M**inimal **S**ubset **A**pproach) samples keyframes online. In a sliding window, it picks the subset of frames that best balances two objectives:

- 🔁 **Redundancy minimization** — drop frames that look alike in descriptor space.
- 🧩 **Information preservation** — keep the frames the window still needs.

MSA works in the descriptor's feature space rather than in 3-D space, and needs no manual parameter tuning. On diverse public datasets it lowers false positives in place recognition and improves ATE and RPE over naive samplers, while cutting memory and computation in loop closure detection and pose graph optimization.

<p align="center">
  <img src="figures/ral25_pipeline.png" alt="MSA pipeline" width="75%"/>
</p>

## 📰 Latest News

- **[2026-12-09]** 🏷️ **v1.0.1** — `RMIP_Online` drops redundant work: each window's gaps are measured once and every subset's descriptors gathered once, subsets are no longer checked against the bounds twice, and accepted keyframes are a set. The same choices, about 18 % faster.
- **[2026-12-07]** 🏷️ **v1.0.0** — MSA is now the installable `optkey` package: an online sampler, [`RMIP_Online`](docs/library.md), and the paper's baselines in `optkey.baselines`. The code as it was before stays under the tag [`ral25`](https://github.com/LTU-RAI/opt-key/tree/ral25).
- **[2026-10-21]** 🧩 **InLiER support** — the learning-free [InLiER](https://github.com/LTU-RAI/InLiER) as a descriptor: MINT for sampling, the full pipeline for place recognition. See [Descriptors](docs/descriptors.md#inlier).
- **[2026-01-09]** 🎉 **Code released** — the precision-recall evaluation on four datasets, with the live view above.
- **[2025-11-25]** 📄 The **published RA-L version** is out — IEEE Robotics and Automation Letters, vol. 11, no. 1, pp. 738–745, [10.1109/LRA.2025.3636035](https://doi.org/10.1109/LRA.2025.3636035).
- **[2025-01]** 📤 The paper is **submitted**, and the preprint is on [arXiv](https://arxiv.org/abs/2501.01791).
- **[2024-10]** 🏅 An earlier version wins the **Best Paper Award** at the IROS 2024 workshop [Standing the Test of Time](https://montrealrobotics.ca/test-of-time-workshop/papers/).

## 🚀 Quickstart

Python ≥ 3.8 (tested on 3.8 and 3.12). The package needs only numpy, scipy and tqdm. Full details are in [Installation](docs/installation.md).

```bash
git clone https://github.com/LTU-RAI/opt-key.git
cd opt-key
python3 -m venv .venv && . .venv/bin/activate
pip install -e .

python3 -c "import optkey; print(optkey.__version__)"
# 1.0.1
```

### As a library

MSA runs online: give it every candidate, and it returns the ones it accepts as keyframes.

```python
from optkey import RMIP_Online

msa = RMIP_Online(window_size=10, alpha=1.0, beta=1.0, seed=0)
for index, (pose, descriptor) in enumerate(stream):   # 4x4 pose, descriptor vector or matrix
    accepted = msa.update(index, pose, descriptor)     # indices accepted on this call
```

Custom similarity, the scores of each optimization and the baselines are in [Library API](docs/library.md).

## 🕹️ Run

The example compares the samplers by precision-recall in place recognition. Point a config in `config/` at your dataset and descriptor ([Data](docs/data.md), [Descriptors](docs/descriptors.md)), then:

```bash
pip install pyyaml matplotlib                                   # the examples only
python3 examples/pr_example.py --config config/kitti_pr_config.yaml
python3 examples/pr_example.py --config config/kitti_pr_config.yaml --live   # with the live view
```

Results print to the console and save as a plot in `results/`. KITTI 00 with OverlapTransformer:

<p align="center">
  <img src="results/pr_curve_SemanticKitti_00_ot.png" alt="Precision-recall on KITTI 00" width="75%"/>
</p>

## 📚 Documentation

| guide | what's in it |
|---|---|
| [Installation](docs/installation.md) | prerequisites, conda or venv, what the examples and descriptors need |
| [Library API](docs/library.md) | `RMIP_Online`, its parameters, custom similarity, the baselines |
| [Data](docs/data.md) | the supported datasets, and how to add your own |
| [Descriptors](docs/descriptors.md) | OverlapTransformer, Scan Context and InLiER, and how to add your own |
| [Evaluation](docs/evaluation.md) | configuration, sampling methods, results, the live view |

## 🔜 Roadmap

- 🧮 An example with iSAM2 pose graph optimization.
- 🤖 A ROS 2 wrapper.

## 🙏 Acknowledgements

We thank the authors of [**OverlapTransformer**](https://github.com/haomo-ai/OverlapTransformer) and [**Scan Context**](https://github.com/gisbi-kim/scancontext), whose descriptors the examples use, and of [**KITTI**](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), [**SemanticKITTI**](https://semantic-kitti.org), [**Apollo-SouthBay**](https://developer.apollo.auto/southbay.html), [**MulRan**](https://sites.google.com/view/mulran-pr/dataset) and [**Newer College**](https://ori-drs.github.io/newer-college-dataset/), the datasets they run on.

## 📝 Citation

If you find **opt-key** useful in your research, please consider citing:

```bibtex
@article{stathoulopoulos2025msa,
  author={Stathoulopoulos, Nikolaos and Kanellakis, Christoforos and Nikolakopoulos, George},
  journal={IEEE Robotics and Automation Letters},
  title={{A Minimal Subset Approach for Informed Keyframe Sampling in Large-Scale SLAM}},
  year={2026},
  volume={11},
  number={1},
  pages={738-745},
  doi={10.1109/LRA.2025.3636035}
}
```

🏅 An earlier version was presented and won the Best Paper Award at the IROS 2024 workshop [Standing the Test of Time: Retrospective and Future of World Representations for Lifelong Robotics](https://montrealrobotics.ca/test-of-time-workshop/papers/).

## 📬 Contact

Questions or issues: [niksta@ltu.se](mailto:niksta@ltu.se) or open an issue
[here](https://github.com/LTU-RAI/opt-key/issues).
