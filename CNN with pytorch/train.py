import torch 
import torch.nn as nn 
import torch.optim as optim  # optimizers are used to update the weights of the model based on the computed gradients
from torch.utils.data import DataLoader  # DataLoader is used to load data in batches and shuffle it during training
from torchvision import datasets, transforms  # torchvision provides popular datasets and transformations for data augmentation. datasets is used to load datasets like MNIST, while transforms is used to apply transformations to the data (e.g., converting images to tensors, normalizing them).
from model import MNISTCNN




def get_data_loaders(batch_size=64):   # This function is responsible for downloading the MNIST dataset and preparing it for training and testing. It applies necessary transformations to the data, such as converting images to tensors and normalizing them. The function returns DataLoader objects for both the training and testing datasets, which will be used to feed data into the model during the training loop.

    """
    Downloads and loads the MNIST dataset.

    Parameters
    ----------
    batch_size : int
        Number of samples per batch

    Returns
    -------
    train_loader : DataLoader
    test_loader : DataLoader
    """ 


    transform = transforms.Compose([ 
        transforms.ToTensor(), 
        transforms.Normalize((0.5,), (0.5,)) ])  # 
    

    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform) # The MNIST dataset is a collection of 28x28 pixel grayscale images of handwritten digits (0-9). The 'train=True' argument indicates that we want to load the training portion of the dataset. The 'download=True' argument tells PyTorch to download the dataset if it is not already present in the specified root directory ('./data'). The 'transform=transform' argument applies the defined transformations (converting images to tensors and normalizing them) to each image in the dataset as it is loaded.
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)   # The 'train=False' argument indicates that we want to load the testing portion of the dataset.


    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True) # The DataLoader is a PyTorch utility that provides an efficient way to iterate over the dataset in batches. The 'batch_size=batch_size' argument specifies how many samples should be included in each batch. The 'shuffle=True' argument ensures that the data is shuffled at the beginning of each epoch, which helps to improve the generalization of the model by preventing it from learning the order of the data.
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False) # For the test loader, we typically do not shuffle the data since we want to evaluate the model on the same set of test samples in a consistent order.

    return train_loader, test_loader 




def train_model(model, train_loader, test_loader, loss_function, optimizer, device, epoch, num_epochs):  # This function is responsible for training the neural network model. It takes the model, training and testing data loaders, loss function (criterion), optimizer, device (CPU or GPU), and the number of epochs as input. The function iterates through the specified number of epochs, performing forward passes, computing the loss, backpropagating the gradients, and updating the model's weights using the optimizer. It also evaluates the model on the test set after each epoch to monitor its performance.

    """
    Trains the given model using the provided data loaders, loss function, and optimizer.

    Parameters
    ----------
    model : nn.Module
        The neural network model to be trained.
    train_loader : DataLoader
        DataLoader for the training dataset.
    test_loader : DataLoader
        DataLoader for the testing dataset.
    loss_function : nn.Module
        Loss function to compute the loss.
    optimizer : optim.Optimizer
        Optimizer to update the model's weights.
    device : torch.device
        Device to run the training on (CPU or GPU).
    epoch : int
        Current epoch number.
    num_epochs : int
        Number of epochs to train the model.

    Returns
    -------
    None
    """ 

    model.train() # Sets the model to training mode, which enables features like dropout and batch normalization to work correctly during training.
    running_loss = 0.0  
    epoch_loss = 0.0 



    for i, (images, labels) in enumerate(train_loader): 
        images = images.to(device) # Moves the input images to the specified device (CPU or GPU) for computation.
        labels = labels.to(device) # Moves the corresponding labels to the same device as the images.

        optimizer.zero_grad() # Clears the gradients of all optimized parameters. This is necessary because by default, gradients are accumulated in PyTorch, so we need to reset them before each backward pass.

        outputs = model(images) # Performs a forward pass through the model to compute the output predictions for the input images.

        loss = loss_function(outputs, labels) # Computes the loss between the predicted outputs and the true labels. 
        loss.backward() # Computes the gradient of the loss with respect to the model's parameters (weights and biases) using backpropagation.

        optimizer.step() # Updates the model's parameters based on the computed gradients. This step is where the learning happens, as the optimizer adjusts the weights to minimize the loss.

        optimizer.zero_grad() # Clears the gradients of all optimized parameters for the next iteration.
        running_loss += loss.item() # Accumulates the loss for monitoring purposes. The 'loss.item()' method retrieves the scalar value of the loss, which is added to 'running_loss' to keep track of the total loss over the batches. 
        epoch_loss += loss.item() # Accumulates the loss for the current epoch, which will be used to compute the average loss at the end of the epoch.


        if (i + 1) % 100 == 0: # Every 100 batches, the average loss is printed to monitor the training progress. This helps to understand how well the model is learning over time.
            print(f'Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {running_loss / 100:.4f}')  
            running_loss = 0.0 # Resets the running loss after printing to start accumulating for the next set of batches.
            
        
    return epoch_loss / len(train_loader) # After the training loop, the average loss over all batches is returned. This provides a measure of how well the model is performing on the training data after one epoch.





def evaluate_model(model, test_loader, device): # This function is responsible for evaluating the performance of the trained model on the test dataset. It takes the model, test data loader, and device as input. The function sets the model to evaluation mode, iterates through the test data, and computes the accuracy of the model's predictions compared to the true labels.

    """
    Evaluates the model on the test dataset.

    Parameters
    ----------
    model : nn.Module
        The neural network model to be evaluated.
    test_loader : DataLoader
        DataLoader for the testing dataset.
    device : torch.device
        Device to run the evaluation on (CPU or GPU).

    Returns
    -------
    float
        Accuracy of the model on the test dataset.
    """ 

    model.eval() # Sets the model to evaluation mode, which disables features like dropout and batch normalization that are only used during training.
    correct = 0 
    total = 0  

    with torch.no_grad(): # Disables gradient calculation, which reduces memory consumption and speeds up computations during evaluation since we don't need to compute gradients for backpropagation.
        for images, labels in test_loader: 
            images = images.to(device) # Moves the input images to the specified device (CPU or GPU) for computation.
            labels = labels.to(device) # Moves the corresponding labels to the same device as the images.

            outputs = model(images) # Performs a forward pass through the model to compute the output predictions for the input images.

            _, predicted = torch.max(outputs.data, 1) # Retrieves the predicted class labels by finding the index of the maximum value in the output tensor along dimension 1 (the class dimension).

            total += labels.size(0) # Increments the total count of samples by adding the batch size (number of labels in the current batch).
            correct += (predicted == labels).sum().item() # Increments the count of correct predictions by comparing the predicted labels with the true labels and summing up the number of matches received as a tensor. 

    accuracy = 100* correct/total 
    return accuracy 


def main() : 

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Checks if a GPU is available and sets the device accordingly. If a GPU is available, it will use 'cuda'; otherwise, it will fall back to 'cpu'. 
    print(f'Using device: {device}') # Prints the device being used for training and evaluation.

    train_loader, test_loader = get_data_loaders() # Calls the function to get the training and testing data loaders for the MNIST dataset.
    model = MNISTCNN().to(device) 
    loss_function = nn.CrossEntropyLoss() # Defines the loss function to be used during training. CrossEntropyLoss is commonly used for multi-class classification problems, as it combines LogSoftmax and NLLLoss in one single class.
    optimizer = optim.Adam(model.parameters(), lr=0.001) # Initializes the Adam optimizer with the model's parameters and a learning rate of 0.001. Adam is an adaptive learning rate optimization algorithm that is widely used for training deep learning models.


    epoch = 3
    train_losses = []
    test_accuracies = []

    for i in range(epoch):  
        train_loss = train_model(model, train_loader, test_loader, loss_function, optimizer, device, i, epoch) # Calls the training function for each epoch to train the model on the training data and compute the average loss for that epoch.
        accuracy = evaluate_model(model, test_loader, device) # Evaluates the model's performance on the test dataset after each epoch to monitor its accuracy.

        train_losses.append(train_loss)
        test_accuracies.append(accuracy)
        print(f'Epoch [{i + 1}/{epoch}], Train Loss: {train_loss:.4f}, Test Accuracy: {accuracy:.2f}%') 


    torch.save(model.state_dict(), 'mnist_cnn.pth') # Saves the trained model's state dictionary (which contains the model's parameters) to a file named 'mnist_cnn.pth'. This allows you to load the model later for inference or further training without having to retrain it from scratch. 
    print('Model saved to mnist_cnn.pth') 

    return train_losses, test_accuracies


if __name__ == '__main__':
    main()  



