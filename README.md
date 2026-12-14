# VMR · Coarse-to-Fine 3D Motion Retrieval

Search a motion library from a reference video. VMR takes the 22 body joints reconstructed from the clip and returns ranked motion IDs. **U6** finds candidates with six representative poses and spherical IVF, then reranks them with constrained Tensor-DTW to compare how poses change over time. This repository accompanies *Coarse-to-Fine 3D Human Motion Retrieval from Video Using Pose Matching and Temporal Alignment* by JunGyu Park and Jong-Hyun Kim.

## Try it on CPU

The demo generates its own joint sequences. It uses the U6 search engine and needs no videos, checkpoints, or gallery downloads.

```bash
# Linux, from the repository root with Python 3.11
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python tools/demo_u6.py --scenario temporal
```

```powershell
# Windows PowerShell, from the repository root
.\setup_cpu.ps1
& .\.venv\Scripts\python.exe tools/demo_u6.py --scenario temporal
```

The query raises an arm with a slower start than the gallery motion. A second candidate contains the same poses in reverse order. Check `order_comparison` in the JSON output. Both candidates have the same pose coverage, and `arm_lift` ranks first after DTW. This small synthetic example illustrates temporal matching. The gallery fits within the candidate budget.

## What the code does

```mermaid
flowchart LR
    A["Reconstructed joints<br/>T × 22 × 3"] --> B["Align facing and<br/>remove pelvis translation"]
    B --> C["Six pose tokens<br/>6 × 66"]
    B --> D["Position and frame differences<br/>64 × 132"]
    C --> E["IVF and pose coverage<br/>up to 100 candidates"]
    E --> F["Constrained Tensor-DTW"]
    D --> F
    F --> G["Ranked motion IDs"]
```

| Stage | Where to read |
| --- | --- |
| Read joints and resample to 20 fps | [`load_motion`](run.py) and [`nearest_resample`](src/pipeline/humanml3d_adapter.py) |
| Align the initial facing direction and build the two descriptors | [`canonicalize_joints`](src/simlab/canonical.py), [`_frame_tokens` and `_sequence`](src/pipeline/ann_tensor_dtw.py) |
| Probe the spherical index and score pose coverage | [`_token_hits` and `_pose_compatibility`](src/pipeline/ann_tensor_dtw.py) |
| Align the sequences and return retrieval results | [`_tensor_dtw` and `FinalANNDTWIndex.search`](src/pipeline/ann_tensor_dtw.py) |

The repository contains the retrieval implementation and the TMR cosine baseline. Video reconstruction uses pretrained GVHMR in a separate environment. See the [paper-to-code map](docs/PAPER_IMPLEMENTATION.md) for the equations and differences between the manuscript and the retained implementation.

## Research evaluation

| Method | R@1 | MRR |
| --- | ---: | ---: |
| TMR global cosine | 87.72% | 0.9050 |
| U6 | **96.49%** | **0.9737** |

Paper Table 3 reports exact-instance retrieval on the same 57 reconstructed video queries and 668 non-mirrored HumanML3D gallery motions. The target is the original motion asset used to make each query video. These results come from the retained RAW descriptor implementation. The [Table 3 evidence file](docs/evidence/paper_table3.json) records the evaluation command, conditions, and source hashes.

## Run a local gallery

For full-gallery inference, restore the frozen assets from the original `VMR_20261027` package. The [installation guide](docs/INSTALL.md) lists the exact inputs and assets. This source release includes the synthetic demo and tests. The gallery, pretrained weights and original clips have separate access requirements.

```bash
python tools/import_assets.py --source "/path/to/VMR_20261027"
python run.py check
python run.py query --motion examples/jump.npy --model u6 --device cpu --output output/u6.json
```

The query takes a `(T, 22, 3)` NPY in HumanML3D joint order with Y up. A plain array is interpreted as 20 fps unless you set `--fps`. Results contain motion IDs, ranks and scores. Smaller DTW distances rank higher. `--model d20` enables the event-routing deployment path and is the CLI default. `--model cosine` uses the pretrained TMR baseline.

Run `python run.py check --code-only` and `python -m pytest -q` to check a source checkout. Tests requiring local assets report a skip until the data is available. The [CPU workflow](.github/workflows/smoke.yml) is configured to run these checks and the demo on GitHub.

Third-party notices are in [HumanML3D's license](references/HumanML3D/LICENSE) and [TMR's license](licenses/TMR_LICENSE.txt). No license has been assigned to the project-specific code.
