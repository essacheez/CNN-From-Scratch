# CNN from scratch for digit classification

<p align="center">
  <img src="./figures/predictions.png" alt="Sample Predictions" width="900">
</p>

A CNN built from scratch in NumPy, with no deep learning framework. The model is trained on the scikit-learn digits dataset and classifies handwritten digits (0-9).

## Architecture

The model is built from the ground up with the following components:

- **Convolution Layer** - sliding kernel over input with learned weights and bias
- **ReLU** - element-wise activation applied after convolution
- **Flatten** - reshapes feature maps into a 1D vector per sample
- **Linear Layer** - fully connected layer with learned weights and bias
- **Softmax** - converts logits to class probabilities

### Default Config

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 25 |
| Learning Rate | 0.01 |
| Batch Size | 32 |
| Kernel Size | 5 |
| Out Channels | 3 |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the training script directly. The model trains for 25 epochs using mini-batch gradient descent with CrossEntropy loss and prints the accuracy on the test set:

```bash
python main.py
```

After training, three plots are saved to the `figures/` directory: training loss curve, sample predictions, and a confusion matrix.
