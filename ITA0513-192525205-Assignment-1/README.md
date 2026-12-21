# ITA0513 – Computer Vision – Assignment 1 (CO1)

Apply, Compare and Justify Image Acquisition, Formation and Processing Techniques for a Vision-Based Tablet Blister-Pack Inspection Line

| | |
|---|---|
| **Name** | Saai Vardhan D |
| **Register Number** | 192525205 |
| **Course** | ITA0513 – Computer Vision (Slot A) |
| **Faculty** | Lourdu Mahimai Doss |
| **Report** | [REPORT.md](REPORT.md) (also submitted as a Word document) |

## Environment used

| Item | Value |
|---|---|
| Machine for the runs in `outputs/` | Cloud Linux sandbox |
| OS | Ubuntu 24 |
| Python | 3.12.3 |
| Libraries | OpenCV 5.0.0, NumPy 2.5.4, Matplotlib |
| Data | Simulated blister strips (no camera or plant images) |

Install the libraries:

    pip install -r requirements.txt

## Repository layout and how to run each task

| Folder | Task | Command |
|---|---|---|
| `Task01/` | Inspection approaches and agreement study | `sh Task01/run.sh` |
| `Task02/` | Low, mid and high-level pipelines | `sh Task02/run.sh` |
| `Task03/` | RGB, HSV and L*a*b* colour check | `sh Task03/run.sh` |
| `Task04/` | 4, 8 and m-connectivity | `sh Task04/run.sh` |
| `Task05/` | Sensor arrangements, blur and skew | `sh Task05/run.sh` |
| `Task06/` | Spatial sampling | `sh Task06/run.sh` |
| `Task07/` | Quantization | `sh Task07/run.sh` |
| `Task08/` | Optics and lighting | `sh Task08/run.sh` |
| `Task09/` | Complete front-end configurations | `sh Task09/run.sh` |
| `Task10/` | Adapted front-end | `sh Task10/run.sh` |

`common/common.py` holds the shared strip renderer, dataset and classifier. Each task writes to its own `outputs/` folder.

## Not yet done
Manual grading by three evaluators, the physical dome experiment and the pretrained-model tests have not been run. Timings vary between computers.
