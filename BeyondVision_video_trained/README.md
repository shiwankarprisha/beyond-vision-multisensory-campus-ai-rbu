# BeyondVision

Two parts, two environments (keep them separate):

## 1. Sports detection (YOLO)  - uses .venv
    .venv\Scripts\activate          (pip install -r requirements_sports.txt)
    python train.py
    python test.py

Dataset: dataset/ (Roboflow export, classes: 0 person, 1 skateboard, 2 sports_ball).

## 2. MIT Lecture Understanding System  - uses .venv_lecture (Python 3.11)
    py -3.11 -m venv .venv_lecture
    .venv_lecture\Scripts\activate  (pip install -r requirements_lecture.txt)
See lecture_system/README.md for the run order, then:
    streamlit run lecture_system/app.py
