import cv2
import json


def crop_spaces(image):
    with open("parking_zones.json") as file:
        zones = json.load(file)

    h, w = image.shape[:2]

    return {
        name: image[
            int(y * h):int((y + rh) * h),
            int(x * w):int((x + rw) * w)
        ]
        for name, (x, y, rw, rh) in zones.items()
    }


if __name__ == "__main__":

    image = cv2.imread("highres.jpg")

    if image is None:
        raise RuntimeError("Could not load snapshot")

    height, width = image.shape[:2]

    scale = min(1, 1200 / width, 700 / height)

    preview = cv2.resize(
        image,
        (int(width * scale), int(height * scale))
    )

    ph, pw = preview.shape[:2]

    zones = {}

    for name in ["space1", "space2"]:

        print(f"Draw the region for {name}")

        x, y, w, h = cv2.selectROI(
            name,
            preview,
            showCrosshair=True
        )

        cv2.destroyAllWindows()

        if w == 0 or h == 0:
            raise SystemExit("Selection cancelled")

        zones[name] = [
            x / pw,
            y / ph,
            w / pw,
            h / ph
        ]

    with open("parking_zones.json", "w") as file:
        json.dump(zones, file, indent=4)

    for name, crop in crop_spaces(image).items():
        cv2.imshow(name, crop)

    cv2.waitKey(0)
    cv2.destroyAllWindows()