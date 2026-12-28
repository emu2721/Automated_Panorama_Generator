import os
import cv2
import logging

logger = logging.getLogger(__name__)

def resize_image(image, max_dimension=1200):
    if image is None:
        logger.error("resize_image got None")
        return None
    h, w = image.shape[:2]
    if max(h, w) <= max_dimension:
        return image
    scale = max_dimension / float(max(h, w))
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

def read_images_by_category(folder, max_dimension=1200):
    categories = {}
    if not os.path.isdir(folder):
        logger.error(f"Invalid image folder path: {folder}")
        return categories

    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(exts):
            continue

        category = "".join([c for c in filename if not c.isdigit()]).rstrip("._")
        categories.setdefault(category, [])

        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is None:
            logger.warning(f"Could not read image: {path}")
            continue

        img = resize_image(img, max_dimension=max_dimension)
        if img is not None:
            categories[category].append(img)

    return categories
