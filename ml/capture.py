import cv2
import requests
import numpy as np

from requests.auth import HTTPDigestAuth
from getpass import getpass
from pathlib import Path
from datetime import datetime
from app.parking import crop_spaces

URL = (
    "http://192.168.0.242/ISAPI/Streaming/channels/201/picture"
    "?snapShotImageType=JPEG"
    "&videoResolutionWidth=1920"
    "&videoResolutionHeight=1080"
)

for attempt in range(3):
    password = getpass("CCTV admin password: ")

    try:
        response = requests.get(
            URL,
            auth=HTTPDigestAuth("admin", password),
            timeout=10
        )

        if response.status_code == 401:
            print("Authentication failed. Check your password.")
            continue

        response.raise_for_status()

        print("Successfully connected to CCTV!")
        break

    except requests.exceptions.Timeout:
        print("Connection timed out. Please retry.")

    except requests.exceptions.ConnectionError:
        print("Unable to connect to CCTV. Check your network.")

    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        raise SystemExit(1)

else:
    print("Maximum retry attempts reached.")
    raise SystemExit(1)

image = cv2.imdecode(
    np.frombuffer(response.content, np.uint8),
    cv2.IMREAD_COLOR
)

if image is None:
    raise RuntimeError("Camera did not return a valid image")

height, width = image.shape[:2]

spaces = crop_spaces(image)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for name, crop in spaces.items():

    cv2.imshow(name, crop)
    cv2.waitKey(1)

    label = input(
        f"{name} (empty/honda/toyota/other): "
    ).strip().lower()

    if label not in ["empty", "honda", "toyota", "other"]:
        print("Invalid label, skipping")
        continue

    folder = Path("dataset") / label
    folder.mkdir(parents=True, exist_ok=True)

    filename = folder / f"{name}_{timestamp}.jpg"

    cv2.imwrite(str(filename), crop)

    print(f"Saved {filename}")

cv2.destroyAllWindows()