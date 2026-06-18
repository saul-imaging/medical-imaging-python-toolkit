# Medical Imaging Python Toolkit

Small collection of reproducible Python demos for medical-image enhancement and tomography-style reconstruction experiments.

The repository intentionally avoids shipping DICOM files, patient data, textbooks, large datasets, or third-party PDFs. The demos use synthetic arrays or user-provided images.

## Features

- Simple parallel-beam projection and backprojection demo using a synthetic phantom.
- Wavelet + CLAHE + non-local means enhancement pipeline for grayscale images.
- CLI-friendly scripts with explicit input/output paths.

## Repository Structure

```text
.
├── enhancement/
│   └── wavelet_clahe_nlm.py
├── tomography/
│   └── backprojection_demo.py
├── examples/
├── requirements.txt
└── README.md
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python tomography/backprojection_demo.py --output examples/backprojection_demo.png
```

On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tomography/backprojection_demo.py --output examples/backprojection_demo.png
```

Enhance a local grayscale-compatible image:

```bash
python enhancement/wavelet_clahe_nlm.py input.png output.png
```

## Data Policy

Do not commit DICOM studies, patient-related data, full datasets, textbooks, or copyrighted articles. Keep only code, small synthetic examples, and generated figures that are safe to publish.

