# Classical AI Handwritten Digit Classifiers

An exploration of 1950s pattern recognition and cognitive architectures applied to handwritten digit classification (`0–9`). Rather than relying on modern deep neural networks, this repository implements three interpretable classical architectures whose internal weights, stroke codebooks, and feature activations can be traced step by step.

## Implemented Models

1. **Multi-Class Averaged Perceptron (`src/perceptron.py`):**
   - Implemented using only standard Python and `numpy`.
   - Trains 10 one-vs-rest linear threshold classifiers with learning-rate decay and weight averaging across training updates to stabilize decision boundaries.
   - Exposes exact class activation scores and per-pixel weight contributions for any input digit.

2. **Spatial-Pyramid Bag of Patches (`src/bag_of_patches.py`):**
   - Extracts sliding $3 \times 3$ local image patches and clusters them into 64 stroke primitives ("visual words") via $k$-means clustering.
   - Represents each digit as a normalized 2-level spatial pyramid histogram (global + 4 image quadrants) and classifies via cosine similarity to each digit's mean prototype.

3. **Pandemonium Architecture (`src/pandemonium.py`):**
   - Based on Oliver Selfridge's 1959 hierarchical model of perception:
     - **Image Demons:** Hold raw pixel intensities.
     - **Feature Demons:** 36 named geometric, projection-profile, gradient, symmetry, and loop-enclosure detectors that output activation "shrieks."
     - **Cognitive Demons:** 10 digit detectors (`0–9`) whose attention weights over the Feature Demons are solved via regularized least squares.
     - **Decision Demon:** Selects the Cognitive Demon with the highest weighted evidence and outputs the top geometric features driving the decision.

## Interactive Drawing App 
(`src/interactive_app.py`)

A desktop Tkinter interface for testing all three trained models live on hand-drawn digits:

- **240×240 Drawing Canvas:** Draw any digit (`0–9`) with a mouse or stylus; predictions update automatically on stroke release or via the **Predict Digit** button.
- **Center-of-Mass Preprocessing & Preview:** Crops the drawn bounding box, aligns the ink by its center of mass inside a padded square, and downsamples it to an $8 \times 8$ grid shown live below the canvas.
- **Live Decision Audit Trail:** Displays side-by-side predictions alongside each model's internal reasoning—including Perceptron activation margins, Bag-of-Patches cosine similarity and top stroke cluster IDs, and Pandemonium's loudest Cognitive Demon and top Feature Demon shrieks.

## Outputs

### Model Benchmark & Decision Traces
![Classical AI Benchmark and Decision Traces](results/comparison_and_traces.png?v=2)

### Interactive Drawing Pad Preview
![Interactive Digit Classifier Screenshot](results/user_text_generation.png)

## Project Structure

```text
early-ai-digits/
├── results/
│   ├── comparison_and_traces.png   # Benchmark accuracy chart and model inspection plots
│   └── user_text_generation.png    # Screenshot of the interactive Tkinter drawing pad
├── src/
│   ├── data_loader.py              # Loads 8x8 Digits (default) or 28x28 MNIST with stratified split
│   ├── perceptron.py               # Pure Python + NumPy Averaged Multi-Class Perceptron
│   ├── bag_of_patches.py           # 3x3 patch clustering and 2x2 spatial pyramid classifier
│   ├── pandemonium.py              # 4-layer Pandemonium architecture with feature shriek audit logs
│   ├── main.py                     # Trains all 3 models, prints decision traces, and saves plots
│   └── interactive_app.py          # Tkinter drawing pad for live digit testing and trace inspection
├── requirements.txt                # numpy, scikit-learn, matplotlib
└── README.md