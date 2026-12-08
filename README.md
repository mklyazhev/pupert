# Pupert

Real-time pupil center detection using an Ensemble of 
Regression Trees (ERT) without neural networks.

![](artifacts/sf_cowgirl_demo.gif)

## Pipeline

1. Face detection — HOG + SVM.
2. Eye landmark detection — ERT (12 landmarks).
3. Eye region extraction (ROI).
4. Pupil center prediction — ERT.

## Tech Stack

- Python 3.11
- Dlib
- OpenCV
- NumPy
- Matplotlib
- uv

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Download the [iBUG 300-W dataset](https://dlib.net/files/data/ibug_300W_large_face_landmark_dataset.tar.gz)
and extract it into:

```text
data/ibug_300W_large_face_landmark_dataset/
```

Generate pupil annotations using OpenCV and split the 
dataset into train, validation and test subsets (70/15/15):

```bash
python src/dataset_generator.py
```

## Training and Evaluation

```bash
python src/pupil_detector.py
```

The trained model is saved to 
`artifacts/pupils_detector.dat`.

Evaluation uses mean Euclidean distance in pixels.

## Demo

```bash
python src/cam_demo.py
```

Press `q` to exit.

## References

- [One Millisecond Face Alignment with an Ensemble of Regression Trees](https://openaccess.thecvf.com/content_cvpr_2014/papers/Kazemi_One_Millisecond_Face_2014_CVPR_paper.pdf)
- [Histograms of Oriented Gradients for Human Detection](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf)
- [iBUG 300-W Dataset](https://ibug.doc.ic.ac.uk/resources/300-W/)
