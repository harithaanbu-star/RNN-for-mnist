================================================================================
               MNIST Digit Classification using LSTM (RNN)
    A deep learning project that classifies handwritten digits (0–9)
    using an LSTM-based recurrent neural network on the MNIST dataset.
================================================================================

--------------------------------------------------------------------------------
DATASET
--------------------------------------------------------------------------------

File    : MNIST (loaded directly via tensorflow.keras.datasets.mnist)
Shape   : 70,000 grayscale images of size 28 x 28 pixels
Target  : Digit label (0 to 9 — 10 classes)

Split:
  Training Set : 60,000 images  →  shape: (60000, 28, 28)
  Test Set     : 10,000 images  →  shape: (10000, 28, 28)
  Labels Shape : (60000,)

--------------------------------------------------------------------------------
FEATURES
--------------------------------------------------------------------------------

Input  : 28 x 28 grayscale pixel values, normalized to [0, 1]
         Each image treated as a sequence of 28 timesteps,
         each with 28 features (pixel values per row)
Target : Integer digit label (0–9)

Note: ytrain was also divided by 255 (xtrain, ytrain, xtest = .../255),
which is incorrect — labels should NOT be normalized. This causes the model
to learn wrong target values, which explains the near-zero accuracy observed.

--------------------------------------------------------------------------------
WORKFLOW
--------------------------------------------------------------------------------

1. Data Loading
   * Loaded MNIST dataset via tensorflow.keras.datasets.mnist
   * Split into (xtrain, ytrain) and (xtest, ytest)

2. Preprocessing
   * Normalized pixel values: xtrain / 255, xtest / 255
   * ytrain also divided by 255 — INCORRECT (labels corrupted)
   * No reshaping needed — LSTM accepts (batch, timesteps, features) = (n, 28, 28)

3. Model Building (Functional API)
   * Input layer  : shape=(28, 28) — 28 timesteps of 28 features each
   * LSTM layer   : 128 units — processes the sequence row by row
   * Output layer : Dense(10, activation='softmax') — 10 digit classes

4. Model Compilation
   * Optimizer : Adam
   * Loss      : Sparse Categorical Crossentropy
   * Metric    : Accuracy

5. Model Training
   * Epochs         : 10
   * Validation Split: 10% of training data
   * Each epoch took ~34–38 seconds on CPU

--------------------------------------------------------------------------------
MODEL ARCHITECTURE
--------------------------------------------------------------------------------

Layer (Type)              Output Shape          Parameters
----------------------------------------------------------
Input                     (None, 28, 28)        0
LSTM (128 units)          (None, 128)           80,384
Dense (10, Softmax)       (None, 10)            1,290
----------------------------------------------------------
Total Parameters          : 81,674

Built using Keras Functional API:
  inputs  = Input(shape=(28,28))
  x       = LSTM(128)(inputs)
  outputs = Dense(10, activation='softmax')(x)
  model   = Model(inputs=inputs, outputs=outputs)

--------------------------------------------------------------------------------
RESULTS
--------------------------------------------------------------------------------

Training Accuracy (all epochs) : ~9.88% (flat, no improvement)
Validation Accuracy            : ~9.78% (flat, no improvement)
Training Loss                  : Dropped rapidly to 0.0000 by epoch 6
Validation Loss                : Dropped to 0.0000 by epoch 6

Key Observations:
  - Accuracy stuck at ~9.88% = random guessing for 10 classes (1/10 = 10%)
  - Loss collapsing to 0.0 while accuracy stays at ~10% is a clear sign
    of a corrupted target variable.
  - Root cause: ytrain was normalized by dividing by 255, turning integer
    labels (0–9) into float values near zero (~0.00 to ~0.035).
  - The model minimizes loss against these wrong targets, not the actual
    digit classes.

--------------------------------------------------------------------------------
VISUALIZATION
--------------------------------------------------------------------------------

1. Accuracy Plot (matplotlib)
   - X-axis : Epochs
   - Y-axis : Accuracy
   - Lines  : Training data vs. Testing (validation) data
   - Legend : upper right

--------------------------------------------------------------------------------
REQUIREMENTS
--------------------------------------------------------------------------------

  - Python 3.x
  - TensorFlow >= 2.x (Keras included)
  - matplotlib

Install with:
  pip install tensorflow matplotlib

--------------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------------

Run the script directly — MNIST is auto-downloaded on first run:
  python mnist_lstm.py

--------------------------------------------------------------------------------
NOTES
--------------------------------------------------------------------------------

  * CRITICAL BUG — ytrain should NOT be divided by 255. Labels are
    integers (0–9) and must remain unchanged. Fix:
      xtrain, xtest = xtrain / 255.0, xtest / 255.0
      # Do NOT normalize ytrain or ytest

  * Once the label bug is fixed, LSTM on MNIST typically achieves
    ~98–99% accuracy within 10 epochs.

  * LSTM treats each image as a sequence of 28 rows (timesteps),
    each row having 28 pixel values — a valid approach for MNIST,
    though CNNs are more commonly used for image classification.

  * GPU not supported on native Windows for TensorFlow >= 2.11.
    Use WSL2 or TensorFlow-DirectML for GPU acceleration.

  * The metric is named 'Accuracy' (capital A) in compile(), so history
    keys are 'Accuracy' and 'val_Accuracy' — not lowercase 'accuracy'.

================================================================================
