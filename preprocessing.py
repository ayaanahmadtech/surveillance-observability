from PIL import ImageOps
from torchvision import transforms


def letterbox(image):
    return ImageOps.pad(
        image.convert("RGB"),
        (224, 224),
        color=(0, 0, 0)
    )


transform = transforms.Compose([
    transforms.Lambda(letterbox),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])