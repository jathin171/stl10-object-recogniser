# STL-10 object recogniser: label-efficient learning with self-supervised pretraining

CMP020L016 Deep Learning Applications · Portfolio Project 48 · Jathin Rao Kadaru

A Flask web application that classifies a photo into one of ten object classes
(airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck) and reports its confidence.
It runs locally on a CPU, without the internet, and loads a model trained in Google Colab.
**It is an educational prototype, not a system for real decisions.**

- Training notebook (Colab): `[https://colab.research.google.com/drive/1XKlcV85v5vLtBgw3HIYjq7ii2uvUCM8N?usp=sharing]`
- Video demonstration: `[add unlisted YouTube link]`

## Setup and run

Tested with Python 3.13.9 on macOS 26.3.1 (Apple Silicon). Commands for macOS or Linux:

```bash
git clone https://github.com/jathin171/stl10-object-recogniser.git
cd stl10-object-recogniser
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5001. The app uses port 5001 because macOS uses port 5000 for AirPlay.
To use another port: `PORT=8000 python app.py`. On Windows, activate the environment with
`.venv\Scripts\activate` instead.

`requirements.txt` pins the exact versions used: Flask 3.1.3, numpy 2.5.5, Pillow 13.0.0,
pytest 9.2.0, torch 2.15.0, torchvision 0.29.2.

## Tests and evidence

```bash
python -m pytest -v               # smoke tests, invalid inputs, and notebook-to-app parity
python scripts/parity_report.py   # parity table: notebook vs app probabilities for the same three images
python scripts/time_cpu.py        # CPU time for one prediction on this machine
```

Measured on a MacBook Air (Apple Silicon, CPU only):

| Check | Result |
|---|---|
| Automated tests | 11 of 11 passed (1.7 s) |
| Parity: notebook vs app, 3 validation images, all 10 class probabilities | largest difference 1.2 × 10⁻⁷ (required: below 10⁻³) |
| Time for one prediction (decode + preprocess + model), median of 50 | 5.5 ms |
| Invalid inputs: no file, empty file, text renamed to `.jpg`, file over 10 MB | rejected with a message, no crash |

## Model

ResNet-18, initialised with ImageNet weights and trained on **2,000 labelled STL-10 images**
(200 per class) with **LP-FT**: a linear probe on frozen features first, then fine-tuning of the
whole network starting from that probe (Kumar et al., 2022). The method was chosen on a fixed
validation set of 500 images before the test set was scored.

| Measure (STL-10 test set, 7,966 images) | Result |
|---|---|
| Accuracy | 88.9% |
| Macro F1 | 0.889 (0.887 ± 0.002 over 3 seeds) |
| Expected calibration error | 4.3% |
| Validation macro F1 (500 images), for comparison | 0.885 |
| Weakest classes (test F1) | dog 0.78, cat 0.83 |
| Strongest classes (test F1) | ship 0.94, car 0.94 |

The full study, in the training notebook, compares training from scratch, ImageNet pretraining and
SimCLR self-supervised pretraining at 100 to 2,000 labels. SimCLR pretraining on unlabelled images
added 16 to 27 macro-F1 points over training from scratch, but stayed 7 to 9 points behind ImageNet
pretraining at every budget.

Everything the app needs is loaded from `model/`: the weights (`model.pt`), the normalisation
statistics and input size (`config.json`), and the class order (`classes.json`). Nothing is typed in by hand.

## Data

STL-10 (Coates, Lee and Ng, AISTATS 2011): 5,000 labelled training images, 100,000 unlabelled images
and 8,000 test images, all 96×96. The dataset is not included in this repository.

- **Duplicates.** Pixel-level checks found that the unlabelled set contains exact copies of about 93%
  of the test images (also reported by Yann et al., 2025). The 8,046 unlabelled copies of validation
  and test images were removed before SimCLR pretraining, and the test set was kept.
- **Licence: unresolved.** No licence statement was found. The position is being confirmed with the
  module leader.

## Design

```
browser → app.py (Flask routes) → src/inference.py (Predictor) → src/model.py (ResNet-18)
                                   ↑ src/preprocessing.py (same steps as training)
                                   ↑ src/config.py (reads model/config.json and classes.json)
```

- Photos that are not 96×96 are centre-cropped to a square and resized to 96×96. This is an
  app-side choice. STL-10 images pass through unchanged, so parity with the notebook is exact.
- Transparent images are placed on white. Phone photos are rotated according to their EXIF orientation.
- Files are checked by their content, not their name: a text file renamed to `.jpg` is rejected.
- Predictions with confidence below 50% show a warning. This is a display rule, not a calibrated threshold.
- Uploaded images are processed in memory and are not stored.

## Known limitations

- The model can only choose among the ten classes. A photo of anything else is still assigned one.
- It was trained on photographs at 96×96. Drawings and paintings, unusual framing, and very wide or
  tall images (where the centre crop can cut off the object) may be misclassified. For example, a
  Japanese woodblock print of deer was labelled "airplane" with 51.1% confidence, just above the
  warning threshold.
- Dogs and cats are the most often confused classes.
- The ImageNet weights may have been trained on some STL-10 test images, which are drawn from
  ImageNet. This cannot be checked and may flatter the ImageNet results.

## Test images used in the evaluation (not included in this repository)

| Class | Source and licence |
|---|---|
| ship | Gordon Leggett, CC BY-SA 4.0, via Wikimedia Commons ([file](https://commons.wikimedia.org/wiki/File:2015-09-18_MS_OCEAN_ENDEAVOUR_-_IMO_7625811,_at_Qeqertarsuaq_Island_(Karrat_Fjord),_Greenland.jpg)) |
| airplane | Oleg Volkov, CC BY-SA 4.0, via Wikimedia Commons ([file](https://commons.wikimedia.org/wiki/File:Greenland_Express_Fokker_F100_at_Lviv_International_Airport_(original).jpg)) |
| car | AngMoKio, CC BY-SA 3.0, via Wikimedia Commons ([file](https://commons.wikimedia.org/wiki/File:DTM_Mercedes_W204_DiResta09_amk.jpg)) |
| monkey | Muhammad Mahdi Karim, GFDL 1.2, via Wikimedia Commons ([file](https://commons.wikimedia.org/wiki/File:Monkey_eating.jpg)) |
| deer (woodblock print, failure case) | Ohara Koson, public domain, via Wikimedia Commons ([file](https://commons.wikimedia.org/wiki/File:Moon,_deer,_Miyajima_by_Koson.jpg)) |
| laptop (out-of-scope, predicted truck 97.6%) | Own photo by the author |

## Credits

- PyTorch and torchvision (ResNet-18, ImageNet weights); kornia, for GPU augmentation in the training notebook.
- SimCLR: Chen, Kornblith, Norouzi and Hinton, ICML 2020.
- LP-FT: Kumar, Raghunathan, Jones, Ma and Liang, ICLR 2022.
- STL-10 duplicates: Yann, Zhang and Xing, arXiv:2506.03582, 2025.
- `[AI-use declaration: summarise here, and give the full table in the report appendix, as required by Section 10 of the brief.]`
