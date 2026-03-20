import torch
import torch.nn as nn
from dataset import get_dataloaders
from model import get_resnet18
from utils import train_step, test_step, accuracy_fn, eval_model
from model import BaseModel
from tqdm.auto import tqdm
from pathlib import Path

# Paths
train_dir = "data/train"
test_dir = "data/test"
# Data
train_loader, test_loader, class_names = get_dataloaders(train_dir, test_dir, 32)

# Instanciate the model and train it on some epoch

mini_model = BaseModel(input_shape=3, hidden_unit=32, outpu_shape=4)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=mini_model.parameters(), lr=0.0001)

# Define the number of epoch 
epochs = 10
#print(summary(mini_model, input_size=[1,3,256,256]))
for epoch in tqdm(range(epochs)):
    train_loss, train_acc = train_step(
        model=mini_model,
        dataloader=train_loader,
        optimizer= optimizer,
        loss_fn = loss_fn, 
    )
    test_loss, test_acc = test_step(
        model=mini_model,
        dataloader= test_loader,
        loss_fn= loss_fn, 
    )
    print(f"""
    Epoch {epoch}
    Train loss: {train_loss:.4f} | Train acc: {train_acc:.2f}%
    Test loss: {test_loss:.4f} | Test acc: {test_acc:.2f}%
    """)

# Model 2 resnet18
model = get_resnet18(num_classes=len(class_names))
# Loss + Optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
# Training loop
epochs = 10
for epoch in range(epochs):
    train_loss, train_acc = train_step(model, train_loader, loss_fn, optimizer)
    test_loss, test_acc = test_step(model, test_loader, loss_fn)

    print(f"Epoch {epoch+1}")
    print(f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.2f}%")
    print(f"Test loss: {test_loss:.4f} | Test acc: {test_acc:.2f}%\n")

print(eval_model(model=model,data_loader=test_loader,loss_fn= loss_fn, accuracy_fn=accuracy_fn))
print(eval_model(model=mini_model,data_loader=test_loader,loss_fn= loss_fn, accuracy_fn=accuracy_fn))

MODEL_PATH = Path('outputs/models')
MODEL_PATH.mkdir(parents=True, exist_ok=True)
MODEL_NAME = 'base_model.pth'
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
print(f"Saving model to {MODEL_SAVE_PATH} ...")
torch.save(obj= mini_model.state_dict(), f= MODEL_SAVE_PATH)