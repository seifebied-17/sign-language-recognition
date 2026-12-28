# Sign Language Alphabet Recognition

A CNN (PyTorch) that recognises 24 American Sign Language letters from Sign Language MNIST. J and Z are excluded because they need motion.

**Test accuracy: 99.99%** (7,171 of 7,172). Results vary slightly between runs.

## Run
    pip install -r requirements.txt
    python sign_language_cnn.py

The script downloads the dataset if it is not present.

## Files
- `sign_language_cnn.py`: training and evaluation
- `results.txt`: per-letter scores
- `training_curves.png`, `confusion_matrix.png`: plots
- `sign_model.pt`: trained weights

## Limitations
The dataset is easy and test images resemble training images, so real webcam accuracy would likely be much lower.

## Team
Seif Eldin Mohamed Ebied, [teammate names]
