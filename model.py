import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# Same architecture as CNN in cnn.ipynb
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding="same"),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding="same"),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding="same"),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ImageFolder orders classes alphabetically
CLASS_NAMES = ["FAKE", "REAL"]

# Must match the eval_transforms used in cnn.ipynb
transform = transforms.Compose(
    [
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ]
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)
model.load_state_dict(
    torch.load("best_model_cifake.pth", map_location=device, weights_only=True)
)
model.eval()


def predict(image: Image.Image) -> dict:
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].tolist()
    label_idx = max(range(len(probs)), key=probs.__getitem__)
    return {
        "label": CLASS_NAMES[label_idx],
        "confidence": round(probs[label_idx] * 100, 2),
        "fake_probability": round(probs[0] * 100, 2),
        "real_probability": round(probs[1] * 100, 2),
    }
