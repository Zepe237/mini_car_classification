from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_transform():
    train_transform = transforms.Compose([
        transforms.Resize(size=(224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    test_tranform = transforms.Compose([
        transforms.Resize(size=(224,224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return train_transform, test_tranform
def get_dataloaders(
        train_dir, 
        test_dir,
        BATCH_SIZE
    ):
    train_transform, test_transform = get_transform() 
    train_data = datasets.ImageFolder(
        train_dir, 
        transform=train_transform
    )
    test_data = datasets.ImageFolder(
        test_dir, 
        transform= test_transform
    )

    train_data_loader = DataLoader(
        train_data, 
        batch_size=BATCH_SIZE,shuffle=True
    )
    test_data_loader = DataLoader(
        test_data, 
        batch_size=BATCH_SIZE, 
        shuffle=False
    )
    return train_data_loader, test_data_loader,  train_data.classes