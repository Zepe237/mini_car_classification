import zipfile
from pathlib import Path
import os
import random
import shutil
from pathlib import Path
from icrawler.builtin import BingImageCrawler
from matplotlib import pyplot as plt
from PIL import Image
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision import datasets
import torch 
from tqdm.auto import tqdm
from torchinfo import summary

data_path = Path("data")
image_path = data_path / "BMW_Mercedes_Tesla_Toyota"

if image_path.is_dir():
    print(f"Directory already exist skipt the creation")
else:
    print(f" create the directory {image_path} ...")
    image_path.mkdir(parents= True, exist_ok= True)  
# Unzip

classes = ["BMW car", "Mercedes car", "Tesla car", "Toyota car"]

def download_image(classes:list):
    for c in classes:
        crawler = BingImageCrawler(storage={'root_dir': f"{data_path}/{c.split(' ')[0]}"})
        crawler.crawl(keyword=c, max_num=1000)
#download_image(classes)

def split_data(data_path):
    train_dir = data_path / "train"
    test_dir = data_path / "test"
    train_ratio = 0.8
    
    for classe in classes:
        images = list((data_path / classe.split(' ')[0]).glob("*"))
        random.shuffle(images)
        split = int(len(images)* train_ratio)
        print(f"we have {split} images on {len(images)}")
        train_images = images[:split]
        test_images = images[split:]
        (train_dir / classe.split(' ')[0]).mkdir(parents=True, exist_ok=True)
        (test_dir / classe.split(' ')[0]).mkdir(parents=True, exist_ok=True)
        for img in train_images:
            shutil.move(str(img), train_dir / classe.split(' ')[0] / img.name)
        for img in test_images:
            shutil.move(str(img), test_dir / classe.split(' ')[0] / img.name)
    print("Split dataset terminé")
#split_data(data_path)

# Visualize the data
#random.seed(42)
image_path_list =data_path.glob("*/*/*.jpg") # List path
# random_image_path.parent.stem
def visualize_image(list_path:list, random_image_path, classe):
    image_path_list = list(list_path)
    random_image_path= random.choice(image_path_list)
    print(f"Random image path: {random_image_path}")
    image_classe = classe
    img = Image.open(random_image_path)
    # print metadata
    print(f"Random image path : {random_image_path}")
    print(f"image class: {image_classe}")
    print(f"image height: {img.height}")
    print(f"image width: {img.width}")


    img_as_array = np.array(img)
    plt.figure(figsize=(10,7))
    plt.imshow(img_as_array)
    plt.title(f"Image class: {image_classe} | Image shape: {img_as_array.shape} -> [height, width, color_channlels] ")
    plt.axis(False)
    #plt.show()

# define a transforms
data_transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor()
])

test_transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor()
])
train_dir = data_path / "train"
test_dir = data_path / "test"
# Loading image data using ImageFolder

train_data = datasets.ImageFolder(train_dir, transform=data_transform,target_transform=None)
test_data = datasets.ImageFolder(test_dir, transform=test_transform)

#print(train_data[0])

def plot_transformed_image(image_path:list, transforms, n=3, seed = 42):
    random_image_path = random.sample(image_path, k=n)
    for image_path in random_image_path:
        with Image.open(image_path) as f:
            fig, ax = plt.subplots(nrows=1, ncols=2)
            ax[0].imshow(f)
            ax[0].set_title(f"original \n Size: {f.size}")
            ax[0].axis(False)
            
            # Transform and plot target image
            transform_imaged = transforms(f).permute(1, 2, 0)
            ax[1].imshow(transform_imaged)
            ax[1].set_title(f"Transformed\nShape: {transform_imaged.shape}")
            ax[1].axis("off")

            fig.suptitle(f"Class: {image_path.parent.stem}",
                fontsize =16)
    #plt.show()

#plot_transformed_image(image_path=image_path_list, transforms=data_transform, n=3 )

# img, label = train_data[0]
# print(img)
# print(label)
# print(f"Image tensor {img}")
# print(f"Image shape: {img.shape}")
# print(f"image datatype: {img.dtype}")
# print(f"Image label: {label}")
# print(f"label datatypee: {type(label)}")

# img_permute = img.permute(1,2,0)
# print(f"Original shape:{img.shape} -> [Color_channel, height, width]")
# print(f"Permuted shape:{img_permute.shape} -> [height, width, Color_channel]")
# class_name = train_data.classes
# # Plot the image
# plt.figure(figsize=(10,7))
# plt.imshow(img_permute)
# plt.axis("off")
# plt.title(class_name[label], fontsize = 16)
#plt.show()

# Start building the model
BATCH_SIZE = 32
train_data_loader = DataLoader(dataset= train_data, batch_size=BATCH_SIZE, shuffle= True)
test_data_loader = DataLoader(dataset= test_data, batch_size=BATCH_SIZE, shuffle= False)

print(f"len of train dataloader : {len(train_data_loader)}")
print(f"len of test dataloader : {len(test_data_loader)}")

print(f"len of train : {len(train_data)}")
print(f"len of test  : {len(test_data)}")

class MiniTP(nn.Module):
    def __init__(self, input_shape, hidden_unit, outpu_shape):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(
                in_channels=input_shape,
                kernel_size=3,
                stride=1,
                padding=1,
                out_channels= hidden_unit
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_unit,
                out_channels= hidden_unit,
                kernel_size= 3,
                stride=1, 
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size= 2,
                stride=2,
            )
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden_unit,
                out_channels= hidden_unit,
                stride=1,
                kernel_size= 3,
                padding= 1
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_unit,
                out_channels= hidden_unit,
                kernel_size= 3,
                padding= 1,
                stride=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                in_features=hidden_unit * 16 * 16,
                out_features=outpu_shape
            )

        )
    def forward(self, X):
        return self.classifier(self.conv_block_2(self.conv_block_1(X)))

# Accuracy Metric

def accuracy_fn(y_true, y_pred):
    """Calculates accuracy between truth labels and predictions.

    Args:
        y_true (torch.Tensor): Truth labels for predictions.
        y_pred (torch.Tensor): Predictions to be compared to predictions.

    Returns:
        [torch.float]: Accuracy value between y_true and y_pred, e.g. 78.45
    """
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc
# training function

def training(
        model:torch.nn.Module,
        data_loader: torch.utils.data.DataLoader,
        optimizer : torch.optim.Optimizer,
        loss_fn: torch.nn.Module,
        accuracy_fn,
):  
    train_loss, train_acc = 0,0
    for batch, (X,y) in enumerate(data_loader):
        model.train()
        y_pred= model(X)
        y_pred_prob = y_pred.argmax(dim=1)
        loss = loss_fn(y_pred, y)
        train_loss+= loss.item()
        train_acc+= accuracy_fn(y_true = y, y_pred = y_pred_prob)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # Calculate loss and accuracy per epoch and print out what's happening
    train_loss /= len(data_loader)
    train_acc /= len(data_loader)
    print(f"Train loss: {train_loss:.5f} | Train accuracy: {train_acc:.2f}%")

def testing(
        model: torch.nn.Module,
        data_loader: torch.utils.data.DataLoader,
        loss_fn: torch.nn.Module,
        accuracy_fn
):
    test_loss,test_acc = 0,0
    for batch, (X,y) in enumerate(data_loader):
        model.eval()
        with torch.inference_mode():
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            test_loss+= loss.item()
            test_acc+= accuracy_fn(y_true = y, y_pred= y_pred.argmax(dim=1))
    
#Adjust metrics and print out
    test_loss /= len(data_loader)
    test_acc /= len(data_loader)
    print(f"Test loss: {test_loss:.5f} | Test accuracy: {test_acc:.2f}%\n")



# Instanciate the model and train it on some epoch

mini_model = MiniTP(input_shape=3, hidden_unit=32, outpu_shape=4)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=mini_model.parameters(), lr=0.0001)

# Define the number of epoch 
epochs = 10
#print(summary(mini_model, input_size=[1,3,256,256]))
for epoch in tqdm(range(epochs)):
    training(
        model=mini_model,
        data_loader=train_data_loader,
        optimizer= optimizer,
        loss_fn = loss_fn, 
        accuracy_fn= accuracy_fn
    )
    testing(
        model=mini_model,
        data_loader= test_data_loader,
        loss_fn= loss_fn, 
        accuracy_fn= accuracy_fn
    )
