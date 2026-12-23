import cv2
import torch
import requests
import numpy as np

from PIL import Image
from getpass import getpass
from torch import nn
from torchvision import models, transforms
from requests.auth import HTTPDigestAuth
from app.parking import crop_spaces
from app.preprocessing import transform

checkpoint = torch.load(
    "parking_model.pth",
    map_location="cpu",
    weights_only=True
)

classes = checkpoint["classes"]

model = models.mobilenet_v3_small(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    len(classes)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


URL = (
    "http://192.168.0.242/ISAPI/Streaming/channels/201/picture"
    "?snapShotImageType=JPEG"
    "&videoResolutionWidth=1920"
    "&videoResolutionHeight=1080"
)

for attempt in range(3):
    password = getpass("CCTV admin password: ")

    response = requests.get(
        URL,
        auth=HTTPDigestAuth("admin", password),
        timeout=10
    )

    if response.status_code == 401:
        print("Incorrect password. Try again.")
        continue

    response.raise_for_status()
    break
else:
    raise SystemExit("Authentication failed")

image = cv2.imdecode(
    np.frombuffer(response.content, np.uint8),
    cv2.IMREAD_COLOR
)

if image is None:
    raise RuntimeError("Invalid camera image")

height, width = image.shape[:2]

spaces = {
    "Space 1": image[
        int(height * 0.14):int(height * 0.33),
        int(width * 0.38):int(width * 0.57)
    ],
    "Space 2": image[
        int(height * 0.14):int(height * 0.33),
        int(width * 0.57):int(width * 0.76)
    ]
}

for name, crop in spaces.items():

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = transform(Image.fromarray(rgb)).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = probabilities.max(1)

    vehicle = classes[prediction.item()]
    score = confidence.item() * 100
    if score < 75:
        vehicle = "unknown"

    print(f"{name}: {vehicle.upper()} | Confidence: {score:.2f}%")

    preview = cv2.resize(crop, (500, 250))

    cv2.putText(
        preview,
        f"{vehicle.upper()} {score:.1f}%",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(name, preview)

cv2.waitKey(0)
cv2.destroyAllWindows()