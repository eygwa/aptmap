# RoNIN files: where they came from

Files in `training/` that were copied from RoNIN, and how to get the originals back.

## Sources

| What | Source | Version |
|---|---|---|
| Code (`model_resnet1d.py`, `LICENSE`, `requirements.txt`) | https://github.com/Sachini/ronin | commit `805b7f0f28bb164ce89ada9ac05a9470dbe3d715` (2022-01-13, "Update data distribution to FRDR") |
| Pretrained models, `LICENSE.txt`, `CITATION.txt`, `README.txt`, `frdr-dfdr-checksums.txt` | FRDR dataset release, https://doi.org/10.20383/102.0543 | checksums file generated 2024-09-29 |

## Files

| File here | Original path | License |
|---|---|---|
| `training/model_resnet1d.py` | `source/model_resnet1d.py` (repo) | GPL-3.0 (`LICENSE`) |
| `training/checkpoint_gsn_latest.pt` | `Pretrained_Models/ronin_resnet.zip` → `ronin_resnet/checkpoint_gsn_latest.pt` (FRDR) | SFU non-commercial data/model license (`LICENSE.txt`) |
| `ronin_license/LICENSE` | `LICENSE` (repo) | GPL-3.0 text |
| `ronin_license/LICENSE.txt` | `LICENSE.txt` (FRDR) | SFU data and model license text |
| `ronin_license/CITATION.txt` | `CITATION.txt` (FRDR) | dataset citation |
| `ronin_license/README.txt` | `README.txt` (FRDR) | dataset format spec |
| `ronin_license/requirements.txt` | `requirements.txt` (repo) | RoNIN's Python dependencies |
| `ronin_license/frdr-dfdr-checksums.txt` | `frdr-dfdr-checksums.txt` (FRDR) | official SHA-256s of the release |

## Checksums (SHA-256)

- `checkpoint_gsn_latest.pt`: `5ae5c9e508f2dc9609c25b59d0e3dfd770ecbcde6920cbc5be3c6d9fed8a6346`
- `ronin_resnet.zip` (contains the checkpoint): `7431ac4c87371d634f9eac355fbbf12ee0a346b38c01f7e1809c1953db580168`, matches `frdr-dfdr-checksums.txt`

Check a re-downloaded copy with `shasum -a 256 checkpoint_gsn_latest.pt`.

## Licenses in short

- **Code** (`model_resnet1d.py`): GPL-3.0. Distributing code that includes it means distributing under GPL-3.0.
- **Pretrained weights**: SFU license, non-commercial research and education only. The weights are **not committed** to this repo (`*.pt` is in `.gitignore`); download them from the DOI above.

## Citations

Required by `LICENSE.txt` when reporting results:

> S. Herath, H. Yan, and Y. Furukawa, "RoNIN: Robust Neural Inertial Navigation in the Wild: Benchmark, Evaluations, & New Methods," 2020 IEEE International Conference on Robotics and Automation (ICRA), pp. 3146–3152, 2020.

Dataset:

> Herath, S., Furukawa, Y., Yan, H. (2022). RoNIN: Robust Neural Inertial Navigation. Federated Research Data Repository. https://doi.org/10.20383/102.0543

## Loading the ResNet checkpoint

`model_resnet1d.py` alone doesn't say how the network was configured. From `source/ronin_resnet.py` (`get_model('resnet18')`, the published ResNet model):

```python
from model_resnet1d import ResNet1D, BasicBlock1D, FCOutputModule

window_size = 200
net = ResNet1D(6, 2, BasicBlock1D, [2, 2, 2, 2],
               base_plane=64, output_block=FCOutputModule, kernel_size=3,
               fc_dim=512, in_dim=window_size // 32 + 1, dropout=0.5, trans_planes=128)
```

Defaults: `window_size=200`, `step_size=10`. Input preprocessing (gyro + acceleration rotated into a gravity-aligned frame) is in `source/data_glob_speed.py`. Re-clone at the commit above to read it:

```bash
git clone https://github.com/Sachini/ronin.git && git -C ronin checkout 805b7f0
```
