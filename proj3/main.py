import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from PIL import Image
import csv
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms


class Net(nn.Module):
    def __init__(self, num_classes=50):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        self.pool4 = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc1(x)
        return x


device = torch.device("cuda")
net = Net()
net = torch.load("cw_3/lab_3/model30.pt", weights_only=False, map_location=device)
net = net.to(device)
net.eval()

# Load images from folder
image_folder = "cw_3/lab_3/test_all"
image_paths = [os.path.join(image_folder, fname) for fname in os.listdir(image_folder)]


predictions = []
image_names = []


class ImageDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        filename = os.path.basename(image_path)
        return image, filename


dataset = ImageDataset(image_paths, transform=transforms.ToTensor())
dataloader = DataLoader(dataset, batch_size=32)

with torch.no_grad():

    for images, filenames in dataloader:
        images = images.to(device)
        outputs = net(images)
        _, predicted = torch.max(outputs, 1)

        predictions.extend(predicted.cpu().numpy())
        image_names.extend(filenames)


csv_file = "preds.csv"
with open(csv_file, mode="w", newline="") as file:
    writer = csv.writer(file)
    for img_name, pred in zip(image_names, predictions):
        writer.writerow([img_name, pred])

print(f"Predictions saved to {csv_file}")

