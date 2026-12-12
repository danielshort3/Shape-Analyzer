# Shape Analyzer

I compared five QuickDraw shape classes to find where the classifier confuses similar drawings. A small CPU model identified **4,148 of 5,000 sketches (82.96%)** in one balanced holdout. It confused hexagons with octagons in either direction 481 times, accounting for 56.5% of its 852 errors.

The measured model has two convolutional layers. The serverless demo uses a separate ResNet18 architecture. This checkout lacks the trained ResNet18 weights, so the table applies only to the CPU baseline.

## Reproduce the comparison

Use Python 3.13 and install PyTorch and NumPy. The recorded run used CPU PyTorch 2.15.0 and NumPy 2.5.4 with four threads. Download the five [Google Quick, Draw! bitmap arrays](https://github.com/googlecreativelab/quickdraw-dataset) into a local directory, then run the benchmark from the repository root. The bitmap data is subject to the dataset's [CC BY 4.0 attribution terms](https://creativecommons.org/licenses/by/4.0/).

```bash
python -m pip install numpy torch
python -c "from pathlib import Path; from urllib.request import urlretrieve; from shape_analyzer.config import cfg; d=Path('qd_cache'); d.mkdir(exist_ok=True); [urlretrieve('https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'+s+'.npy', d/(s+'.npy')) for s in cfg.CLASSES]"
python -m shape_analyzer.benchmark --cache qd_cache
```

[Recorded counts and input fingerprints](benchmark.json) include the file SHA-256 values. The classifier takes normalized 28 × 28 bitmaps, trains for five fixed epochs with Adam and evaluates once. Seed 42 determines the split, initial weights and minibatch order. Hardware and library versions can affect exact results.

| Actual class | Circle | Triangle | Square | Hexagon | Octagon | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Circle | 921 | 4 | 16 | 10 | 49 | 92.1% |
| Triangle | 9 | 965 | 16 | 1 | 9 | 96.5% |
| Square | 10 | 9 | 958 | 2 | 21 | 95.8% |
| Hexagon | 50 | 6 | 24 | 603 | 317 | 60.3% |
| Octagon | 101 | 4 | 30 | 164 | 701 | 70.1% |

Each row contains 1,000 held-out drawings. The five count columns are predictions. A useful next test would compare corner-sensitive features on a separate validation set before touching another holdout.

## Split design

The earlier pipeline drew development and holdout samples independently, so the same drawing could enter both. [The shared split](shape_analyzer/split.py) now makes one seeded permutation per class. Its first 50,000 indices are for development, the next 10,000 for evaluation. The CPU baseline uses the first 5,000 development and 1,000 evaluation rows per class. It rejects exact image matches across those subsets. Bitmap files do not identify artists, so artist independence is unknown. The balanced sample does not measure performance on live drawings.

## Original ResNet18 pipeline

Install `requirements.txt` and run `python shapes_pipeline.py` to train the larger model. Development rows are divided 90/10 for fitting and validation. Validation loss selects the checkpoint. The exported weights go to `checkpoints/model.pt`. The bitmap cache stores source indices and resizes images on demand. If you have older generated archives, keep a backup and regenerate the two files together.

```bash
python -c "from shape_analyzer.data import build_qd_dataset, build_qd_holdout; build_qd_dataset(force=True); build_qd_holdout(force=True)"
```

Start the local demo with the following command, draw with the mouse and press **s** to classify.

```bash
python -c "from pathlib import Path; from shape_analyzer.demo import interactive_demo; interactive_demo(Path('checkpoints/model.pt'))"
```

The [Lambda handler](inference.py) accepts a base64 image and returns a class and confidence. Reproducing the CPU results requires neither that service nor ResNet18 training.

Run `python -m pytest -q` after installing the project requirements and pytest. The tests cover cache rebuild order, split separation, stale archive rejection, image transforms and confusion-matrix orientation.
