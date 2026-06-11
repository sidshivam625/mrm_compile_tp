import torch
import torch.nn as nn
import torch.nn.functional as F

"""
import torch  

This is the foundational library. Think of it as NumPy, but for GPUs. It provides the core data structure—the Tensor—and all the mathematical operations needed to manipulate them.

Role: Handles memory management, tensor creation, and hardware acceleration (CUDA/MPS).

Key usage: Creating data (torch.tensor([1, 2, 3])), changing shapes, and managing gradients.
"""

"""
import torch.nn as nn 

This is the Object-Oriented way to build models. It contains "Modules" which are essentially the building blocks of a neural network.

Role: Defines layers that hold state (learnable weights and biases).

Key characteristic: When you define a layer like nn.Linear(20, 10), PyTorch automatically creates and tracks the weight matrices for you.

Commonly used for: nn.Linear, nn.Conv2d, nn.LSTM, and nn.MSELoss
"""

"""
import torch.nn.functional as F

The rule of thumb is: If the operation doesn't change during training, it belongs in F. If it has weights that need to be learned, it belongs in nn 
In contrast, an nn.Linear layer has to remember its specific weights and biases to work correctly.  

This provides the Stateless or purely functional version of network operations.

Role: Performs operations that do not have learnable parameters.

Key characteristic: Since there are no weights to store, you just pass input through a function and get an output.

Commonly used for: Activation functions (F.relu, F.softmax), pooling operations, and dropout.
"""

"""
The torch.nn module in PyTorch is a core library that provides a wide array of classes and
functions designed to help developers build neural networks efficiently and effectively. It
abstracts the complexity of creating and training neural networks by offering pre-built layers,
loss functions, activation functions, and other utilities, enabling you to focus on designing and
experimenting with model architectures.

Key Components of torch.nn:

1. Modules (Layers):
nn.Module: The base class for all neural network modules. Your custom models and
layers should subclass this class.
○
Common Layers: Includes layers like nn.Linear (fully connected layer), nn.Conv2d
(convolutional layer), nn.LSTM (recurrent layer), and many others.
○
2. Activation Functions:
Functions like nn.ReLU, nn.Sigmoid, and nn.Tanh introduce non-linearities to the
model, allowing it to learn complex patterns.
○
3. Loss Functions:
Provides loss functions such as nn.CrossEntropyLoss, nn.MSELoss, and nn.NLLLoss to
quantify the difference between the model's predictions and the actual targets.
○
4. Container Modules:
○ nn.Sequential: A sequential container to stack layers in order.
5. Regularization and Dropout:
Layers like nn.Dropout and nn.BatchNorm2d help prevent overfitting and improve
the model's ability to generalize to new data.
"""


class MNISTCNN(nn.Module):

    """
    In this relationship, nn.Module is the Parent (Superclass) and MNISTCNN is the Child (Subclass).

    What does the "Child" actually get?
    Because MNISTCNN is a child of nn.Module, it "inherits" a massive inheritance of built-in functionality. You don't see this code in your file, but it's there in the background.
    """

    """
    Convolutional Neural Network for MNIST digit classification.

    Architecture:
    Input Image: 1 x 28 x 28

    Conv Layer 1
        -> 32 filters
        -> kernel size = 3
        -> ReLU
        -> MaxPool   

    output before max pooling: 32 x 26 x 26 (after convolution)

    output of Conv Layer 1: 32 x 13 x 13 (after max pooling)    

    Conv Layer 2
        -> 64 filters
        -> kernel size = 3
        -> ReLU
        -> MaxPool  

    output before max pooling: 64 x 11 x 11 (after convolution)

    output of Conv Layer 2: 64 x 5 x 5 (after max pooling)

    Fully Connected Layers
        -> Flatten
        -> 128 neurons
        -> Output layer (10 classes)
    """

    """
    Yes, in PyTorch MaxPool2d, if the stride is not given, it defaults to the kernel size.

    Mathematically:

    if stride = None

    then PyTorch sets

    stride = kernel_size
    """

    def __init__(self):
        # This is the constructor method. It gets called when you create an instance of the MNISTCNN class.
        # It's where you define the layers and components of your neural network.

        super(MNISTCNN, self).__init__()

        ## FIRST CONVOLUTIONAL LAYER

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3)

        ## FULLY CONNECTED LAYER

        self.fc1 = nn.Linear(in_features=64 * 5 * 5, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=10)

        self.pool = nn.MaxPool2d(kernel_size=2)  # stride length as it is in 2d

    def forward(self, x):
        # This method defines the forward pass of the network.
        # It takes an input tensor x and processes it through the layers defined in the __init__ method.

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = x.reshape(-1, x.shape[1] * x.shape[2] * x.shape[3])

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x