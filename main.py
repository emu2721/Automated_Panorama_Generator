import os
import argparse
import logging

from src.io_utils import read_images_by_category, resize_image
from src.panorama import stitch_images

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main(image_folder, output_dir, debug_dir=None):
    os.makedirs(output_dir, exist_ok=True)
    categories = read_images_by_category(image_folder, max_dimension=1200)

    if not categories:
        raise SystemExit("No images found.")

    for category, images in categories.items():
        if len(images) < 2:
            logger.warning(f"Skipping '{category}': not enough images.")
            continue

        logger.info(f"Stitching category: {category} ({len(images)} images)")
        pano = stitch_images(images, debug_dir=debug_dir, category=category)

        if pano is None:
            logger.error(f"Failed panorama: {category}")
            continue

        pano = resize_image(pano, max_dimension=2000)
        out_path = os.path.join(output_dir, f"panorama_{category}.png")
        import cv2
        cv2.imwrite(out_path, pano)
        logger.info(f"Saved: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_folder", help="Folder with input images")
    parser.add_argument("--output", default="panoramas", help="Output directory")
    parser.add_argument("--debug_dir", default=None, help="If set, saves match visualizations here")
    args = parser.parse_args()
    main(args.image_folder, args.output, args.debug_dir)
