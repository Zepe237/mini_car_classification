# prediction.py
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms, models
import matplotlib.pyplot as plt
import random
from utils import make_prediction
from model import BaseModel  # Assure-toi que BaseModel est dans model.py

# ======= Config =======
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_FOLDER = "data/test"
N_SAMPLES = 8
NUM_CLASSES = 4  # BMW, Mercedes, Tesla, Toyota

# ======= Transformations =======
# Same preprocessing as the test set during training (see dataset.py)
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# ======= Charger model_2: BaseModel =======
model_2 = BaseModel(input_shape=3, hidden_unit=32, outpu_shape=NUM_CLASSES)
checkpoint_path_2 = "outputs/models/base_model.pth"
model_2.load_state_dict(torch.load(checkpoint_path_2, map_location=DEVICE))
model_2.to(DEVICE)
model_2.eval()

# ======= Préparer les images =======
image_paths = list(Path(IMAGE_FOLDER).glob("*/*.jpg"))
if len(image_paths) == 0:
    raise ValueError(f"Aucune image trouvée dans {IMAGE_FOLDER} !")

selected_paths = random.sample(image_paths, min(N_SAMPLES, len(image_paths)))

image_tensors = []
true_labels = []
for path in selected_paths:
    img = Image.open(path).convert("RGB")
    img_tensor = transform(img)
    image_tensors.append(img_tensor.to(DEVICE))
    true_labels.append(path.parent.stem)  # Nom du dossier = classe vraie

# ======= Prédictions =======
preds_model_2 = make_prediction(model_2, image_tensors)
class_names = ["BMW", "Mercedes", "Tesla", "Toyota"]

# ======= Affichage graphique =======
plt.figure(figsize=(12, N_SAMPLES * 3))
for i, path in enumerate(selected_paths):
    img = Image.open(path).convert("RGB")
    plt.subplot(N_SAMPLES, 1, i+1)
    plt.imshow(img)
    
    pred2 = class_names[preds_model_2[i].argmax().item()]
    true_label = true_labels[i]
    
    # couleur verte si correct, rouge si erreur
    color = "green" if pred2 == true_label else "red"
    
    plt.title(f"Vraie classe: {true_label} | BaseModel: {pred2}", color=color)
    plt.axis(False)

plt.tight_layout()
plt.show()