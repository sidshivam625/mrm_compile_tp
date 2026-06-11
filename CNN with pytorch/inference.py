"""
inference.py

Loads a trained CNN model and performs digit prediction
on test images from the MNIST dataset.
"""  

import model
import torch 
from torchvision import datasets, transforms  


from model import MNISTCNN 


def load_model(model_path, device): 
    model = MNISTCNN().to(device) 
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model 
    
"""    
    When you define model = MNISTCNN(), PyTorch fills all those weights with random numbers. If you try to predict a digit with a fresh model, it’s just guessing blindly.

load_state_dict replaces those random numbers with the "smart" numbers you saved after training for hours.model.eval()  """

    


def predict(model,image, device) : 
    image = image.to(device) 
    with torch.no_grad():  # We don't need gradients for inference, so we wrap it in torch.no_grad() to save memory and speed up computations.
        output = model(image)
        _, prediction = torch.max(output, 1)
    return prediction.item()  




def main(): 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    model_path = "mnist_cnn.pth"  
    model = load_model(model_path, device) 

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ]) 

    test_dataset = datasets.MNIST(root="./data", train=False, transform=transform, download=True) 
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True) 

    for images, labels in test_loader: 
        prediction = predict(model, images, device) 
        print(f"Predicted: {prediction}, Actual: {labels.item()}") 
        break  # Just predict one image for demonstration






if __name__ == "__main__":
    main()