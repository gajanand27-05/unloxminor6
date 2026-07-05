# AI ML Minor Projects - May 2026 Batch

**Student:** Gajanand V D  
**Email:** gajanandvd2005@gmail.com  
**Program:** AI ML - May 2026  
**Institute:** Unlox

---

## Project Structure

```
minor-project-ai-ml-may2026/
├── cnn-image-classification/     # Minor Project 1: CNN for CIFAR-10
│   ├── train.py                 # Main training script
│   ├── requirements.txt         # Dependencies
│   ├── models/                  # Saved models (after training)
│   └── plots/                   # Training plots (after training)
│
└── streamlit-deployment/         # Minor Project 2: Streamlit App
    ├── app.py                   # Streamlit web app
    ├── requirements.txt         # Dependencies
    └── models/                  # Place trained model here
```

---

## Project 1: CNN Image Classification (CIFAR-10)

### Description
Convolutional Neural Network for classifying CIFAR-10 images (10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

### Model Architecture
- 3 Conv2D blocks with BatchNormalization and MaxPooling
- Dropout for regularization
- Dense layers with ReLU activation
- Softmax output for 10 classes

### Training
```bash
cd cnn-image-classification
pip install -r requirements.txt
python train.py
```

### Expected Results
- Test Accuracy: ~84-87%
- Training time: ~5-10 minutes on CPU

### Output Files
- `models/cnn_model.h5` - Trained model
- `models/test_accuracy.txt` - Test accuracy score
- `plots/training_curves.png` - Training/validation curves

---

## Project 2: Streamlit Deployment App

### Description
Interactive web app to classify uploaded images using the trained CNN model.

### Setup
```bash
cd streamlit-deployment
pip install -r requirements.txt
```

### Run App
```bash
streamlit run app.py
```

### Usage
1. Train the CNN model first (Project 1)
2. Copy `cnn-image-classification/models/cnn_model.h5` to `streamlit-deployment/models/`
3. Run the Streamlit app
4. Upload images (32x32 or any size - auto-resized)

---

## Drive Submission

1. Create a Google Drive folder named: `AI_ML_May2026_MinorProjects_GajanandVD`
2. Upload the entire `minor-project-ai-ml-may2026` folder
3. Set sharing to "Anyone with the link" → **Viewer**
4. Copy the shareable link

---

## GitHub Repository

**Suggested repo name:** `ai-ml-minor-projects-may2026-gajanandvd`

```bash
git init
git add .
git commit -m "Initial commit: CNN CIFAR-10 + Streamlit deployment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/ai-ml-minor-projects-may2026-gajanandvd.git
git push -u origin main
```

**Make repo public** for submission.

---

## Checklist Before Submission

- [ ] CNN model trained and saved (`models/cnn_model.h5`)
- [ ] Test accuracy > 80% saved in `models/test_accuracy.txt`
- [ ] Training plots saved in `plots/`
- [ ] Streamlit app runs locally (`streamlit run app.py`)
- [ ] Model copied to `streamlit-deployment/models/`
- [ ] Google Drive folder created with "Anyone with link" access
- [ ] GitHub repo created and made public
- [ ] Both links ready for form submission

---

## Notes

- First time working with CNNs - learned a lot about overfitting, data augmentation, batch normalization
- Streamlit was new - took time to figure out caching and model loading
- CIFAR-10 is small (32x32) so model isn't perfect but works for demo
- Deadline: **Today 11:00 PM**

---

**Contact:** gajanandvd2005@gmail.com | support@unlox.com