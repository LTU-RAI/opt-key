# Data

## Supported datasets

| dataset | handler |
|---|---|
| [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) / [SemanticKITTI](https://semantic-kitti.org/dataset.html#download) | [KITTI_Handler.py](../optkey_utils/KITTI_Handler.py) |
| [Apollo-SouthBay](https://developer.apollo.auto/southbay.html) | [ApolloSouthBay_Handler.py](../optkey_utils/ApolloSouthBay_Handler.py) |
| [MulRan](https://sites.google.com/view/mulran-pr/dataset) | [MulRan_Handler.py](../optkey_utils/MulRan_Handler.py) |
| [Newer College](https://ori-drs.github.io/newer-college-dataset/) | [NewerCollege_Handler.py](../optkey_utils/NewerCollege_Handler.py) |

Download your dataset and check that its structure matches what the handler expects. Each handler file, for example `KITTI_Handler.py`, gives the directory layout it needs.

Then set the dataset name, sequence and paths in your config file (see [Evaluation](evaluation.md#configuration)).

## Your own dataset

1. Create a handler class in `optkey_utils/`, for example `MyDataset_Handler.py`.
2. Implement these methods:
   - `load_poses(pose_path: str) -> Tuple[np.ndarray, np.ndarray]` returns the poses (N×4×4) and their timestamps.
   - `load_scan(scan_path: str) -> np.ndarray` returns a point cloud (N×4) in homogeneous coordinates.
   - `sync_data(pose_timestamps, scan_timestamps) -> np.ndarray` synchronizes the poses to the scans.
3. Add the handler to `init_dataset_handler()` in your example script.
4. Update the config file with your dataset name, sequence and paths.

[KITTI_Handler.py](../optkey_utils/KITTI_Handler.py) and [MulRan_Handler.py](../optkey_utils/MulRan_Handler.py) are reference implementations.
