from __future__ import annotations

import numpy as np

from skinai.constants import IMAGE_SIZE
from skinai.data import preprocess_image


def test_preprocess_shape_and_range(tmp_image_path):
    arr = preprocess_image(tmp_image_path)
    assert arr.shape == (*IMAGE_SIZE, 3)
    assert arr.dtype == np.float32
    assert float(arr.min()) >= 0.0
    assert float(arr.max()) <= 1.0
