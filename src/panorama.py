import os
import gc
import cv2
import numpy as np
import logging

from .features import find_matches, find_homography, save_matches_image

logger = logging.getLogger(__name__)

def get_new_frame_size_and_matrix(H, sec_shape, base_shape):
    if H is None:
        return None

    h, w = sec_shape
    initial = np.array([[0, w - 1, w - 1, 0],
                        [0, 0, h - 1, h - 1],
                        [1, 1, 1, 1]], dtype=np.float32)

    final = H @ initial
    x, y, c = final
    with np.errstate(divide="ignore", invalid="ignore"):
        x = x / c
        y = y / c
        x[np.isinf(x) | np.isnan(x)] = 0
        y[np.isinf(y) | np.isnan(y)] = 0

    min_x, max_x = int(round(x.min())), int(round(x.max()))
    min_y, max_y = int(round(y.min())), int(round(y.max()))

    new_w, new_h = max_x, max_y
    corr = [0, 0]

    if min_x < 0:
        new_w -= min_x
        corr[0] = abs(min_x)
    if min_y < 0:
        new_h -= min_y
        corr[1] = abs(min_y)

    if new_w < base_shape[1] + corr[0]:
        new_w = base_shape[1] + corr[0]
    if new_h < base_shape[0] + corr[1]:
        new_h = base_shape[0] + corr[1]

    x = x + corr[0]
    y = y + corr[1]

    old_pts = np.float32([[0, 0],
                          [w - 1, 0],
                          [w - 1, h - 1],
                          [0, h - 1]])
    new_pts = np.float32(np.stack([x, y], axis=1))

    H_adj = cv2.getPerspectiveTransform(old_pts, new_pts)
    return [new_h, new_w], corr, H_adj

def stitch_image_pair(base_img, sec_img, H):
    out = get_new_frame_size_and_matrix(H, sec_img.shape[:2], base_img.shape[:2])
    if out is None:
        return base_img

    (new_h, new_w), (cx, cy), H_adj = out

    sec_warp = cv2.warpPerspective(sec_img, H_adj, (new_w, new_h))
    base_canvas = np.zeros((new_h, new_w, 3), dtype=np.uint8)
    base_canvas[cy:cy + base_img.shape[0], cx:cx + base_img.shape[1]] = base_img

    mask = np.zeros((new_h, new_w), dtype=np.float32)
    mask[cy:cy + base_img.shape[0], cx:cx + base_img.shape[1]] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=10, sigmaY=10)

    stitched = sec_warp * (1 - mask[..., None]) + base_canvas * mask[..., None]
    stitched = stitched.astype(np.uint8)

    gc.collect()
    return stitched

def stitch_images_opencv(images):
    stitcher = cv2.Stitcher_create()
    status, stitched = stitcher.stitch(images)
    if status != cv2.STITCHER_OK:
        logger.error(f"OpenCV Stitcher error: {status}")
        return None
    return stitched

def stitch_images(images, debug_dir=None, category="category"):
    if len(images) < 2:
        return images[0] if images else None

    base = images[0]
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    for i in range(1, len(images)):
        matches, base_kp, sec_kp = find_matches(base, images[i])
        if matches is None:
            logger.error("Failed to find matches; fallback to OpenCV Stitcher.")
            return stitch_images_opencv(images)

        H, mask, is_planar, inlier_ratio = find_homography(matches, base_kp, sec_kp)

        if debug_dir:
            out_path = os.path.join(debug_dir, f"{category}_matches_{i:02d}.jpg")
            save_matches_image(base, base_kp, images[i], sec_kp, matches, mask, out_path)

        if (H is None) or (not is_planar):
            logger.warning(f"Fallback to OpenCV Stitcher (inlier_ratio={inlier_ratio:.2f}).")
            return stitch_images_opencv(images)

        base = stitch_image_pair(base, images[i], H)

    return base
