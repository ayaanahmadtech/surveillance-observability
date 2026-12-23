import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image
from torchvision import models

from app.parking import crop_spaces
from app.preprocessing import transform


class TestSurveillance(unittest.TestCase):

    def test_parking_crops(self):

        original = os.getcwd()

        with tempfile.TemporaryDirectory() as directory:

            try:
                os.chdir(directory)

                with open("parking_zones.json", "w") as file:
                    json.dump({
                        "space1": [0, 0, 0.5, 1],
                        "space2": [0.5, 0, 0.5, 1]
                    }, file)

                image = np.zeros((100, 200, 3), dtype=np.uint8)

                spaces = crop_spaces(image)

                self.assertEqual(len(spaces), 2)

                self.assertEqual(
                    spaces["space1"].shape,
                    (100, 100, 3)
                )

            finally:
                os.chdir(original)

    def test_preprocessing(self):

        image = Image.new("RGB", (320, 100))

        tensor = transform(image)

        self.assertEqual(
            tuple(tensor.shape),
            (3, 224, 224)
        )

    def test_model_output(self):

        model = models.mobilenet_v3_small(weights=None)
        model.eval()

        image = Image.new("RGB", (320, 100))

        output = model(
            transform(image).unsqueeze(0)
        )

        self.assertEqual(output.shape[0], 1)


if __name__ == "__main__":
    unittest.main()