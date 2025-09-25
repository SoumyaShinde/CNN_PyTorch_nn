# CIFAR-10 Image Classification using PyTorch CNN

A Convolutional Neural Network (CNN) implementation using PyTorch for classifying images from the CIFAR-10 dataset.

## Overview

This project contains a Jupyter notebook (`PyTorch.ipynb`) that demonstrates building, training, and saving a CNN model using PyTorch for image classification on the CIFAR-10 dataset.

## Dataset

- **CIFAR-10 Dataset**: Contains 60,000 32x32 color images in 10 classes
- **Training Data**: 50,000 images
- **Test Data**: 10,000 images
- **Image Size**: 32x32x3 (RGB color images)
- **Classes**: 10 different categories
- **Preprocessing**: Normalized to range [-1, 1] using transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

## Model Architecture

The CNN is implemented as a custom `Net` class inheriting from `nn.Module`:

```python
class Net(nn.Module):
    def __init__(self):
        # Conv Layer 1: 3 input channels → 6 output channels, 5x5 kernel
        self.conv1 = nn.Conv2d(3, 6, 5)
        # Max Pooling: 2x2 kernel, stride 2
        self.pool = nn.MaxPool2d(2, 2)
        # Conv Layer 2: 6 input channels → 16 output channels, 5x5 kernel
        self.conv2 = nn.Conv2d(6, 16, 5)
        # Fully Connected Layers
        self.fc1 = nn.Linear(16 * 5 * 5, 120)  # 400 → 120
        self.fc2 = nn.Linear(120, 84)          # 120 → 84
        self.fc3 = nn.Linear(84, 10)           # 84 → 10 (output classes)
```

**Architecture Flow:**
1. Conv2d (3→6) + ReLU + MaxPool2d
2. Conv2d (6→16) + ReLU + MaxPool2d
3. Flatten to 1D vector
4. Fully Connected (400→120) + ReLU
5. Fully Connected (120→84) + ReLU
6. Fully Connected (84→10) - Output layer

## Training Configuration

- **Loss Function**: CrossEntropyLoss
- **Optimizer**: SGD with learning rate 0.001 and momentum 0.9
- **Batch Size**: 4
- **Epochs**: 2
- **Data Loading**: 2 worker threads for data loading
- **Shuffling**: Training data is shuffled, test data is not

## Training Results

**Training Progress (2 epochs):**

Epoch 1:
- [1, 2000] loss: 2.231
- [1, 4000] loss: 1.863
- [1, 6000] loss: 1.669
- [1, 8000] loss: 1.558
- [1, 10000] loss: 1.495
- [1, 12000] loss: 1.464

Epoch 2:
- [2, 2000] loss: 1.384
- [2, 4000] loss: 1.357
- [2, 6000] loss: 1.348
- [2, 8000] loss: 1.307
- [2, 10000] loss: 1.291
- [2, 12000] loss: 1.265

**Final Test Accuracy**: 9.93%

## Files

```
├── PyTorch.ipynb           # Main notebook with complete CNN implementation
└── cifar_net.pth          # Saved model state dictionary (generated after training)
```

## Usage

### Prerequisites

```bash
pip install torch torchvision matplotlib jupyter
```

### Running the Notebook

1. Open the Jupyter notebook:
```bash
jupyter notebook PyTorch.ipynb
```

2. Run all cells sequentially to:
   - Load and preprocess the CIFAR-10 dataset
   - Define the CNN architecture
   - Set up loss function and optimizer
   - Train the model for 2 epochs
   - Evaluate model performance
   - Save the trained model

### Loading the Trained Model

After running the notebook, you can load and use the saved model:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Define the same Net class
class Net(nn.Module):
    # ... (same architecture as in notebook)

# Load the saved model
net = Net()
net.load_state_dict(torch.load('./cifar_net.pth'))
net.eval()  # Set to evaluation mode

# Make predictions
with torch.no_grad():
    outputs = net(test_images)
    _, predicted = torch.max(outputs, 1)
```

## Data Loading Configuration

- **Training DataLoader**: 
  - Batch size: 4
  - Shuffle: True
  - Workers: 2
  - Transform: ToTensor() + Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

- **Test DataLoader**:
  - Batch size: 4
  - Shuffle: False
  - Workers: 2
  - Same transformation as training data

## Technical Details

- **Framework**: PyTorch with torchvision
- **Model Type**: Convolutional Neural Network (CNN)
- **Activation Function**: ReLU for hidden layers
- **Pooling**: MaxPool2d (2x2 kernel, stride 2)
- **Model Saving**: State dictionary saved as 'cifar_net.pth'

## Training Process

The training loop implements:
1. Forward pass through the network
2. Loss calculation using CrossEntropyLoss
3. Backward propagation (loss.backward())
4. Parameter update (optimizer.step())
5. Gradient reset (optimizer.zero_grad())
6. Progress monitoring every 2000 batches

## Performance Notes

The current model achieves 9.93% accuracy on the test set, which indicates the model needs improvement. This low accuracy suggests:
- More training epochs may be needed
- Learning rate might need adjustment
- Model architecture could be enhanced
- Additional regularization techniques could help

## Getting Started

1. Clone this repository
2. Install required dependencies
3. Open and run the PyTorch.ipynb notebook
4. The trained model will be saved as `cifar_net.pth`

## Model Persistence

The notebook demonstrates PyTorch's model saving and loading:
- Save: `torch.save(net.state_dict(), PATH)`
- Load: `net.load_state_dict(torch.load(PATH))`
