import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

def find_matches(base_img, sec_img):
    if base_img is None or sec_img is None:
        return None, None, None

    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError("SIFT not available. Install opencv-contrib-python.")

    sift = cv2.SIFT_create()

    base_gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
    sec_gray = cv2.cvtColor(sec_img, cv2.COLOR_BGR2GRAY)

    base_kp, base_des = sift.detectAndCompute(base_gray, None)
    sec_kp, sec_des = sift.detectAndCompute(sec_gray, None)

    if base_des is None or sec_des is None or len(base_kp) == 0 or len(sec_kp) == 0:
        return None, None, None

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = bf.match(base_des, sec_des)
    matches = sorted(matches, key=lambda m: m.distance)

    return matches, base_kp, sec_kp

def find_homography(matches, base_kp, sec_kp, ransac_thresh=5.0, planar_thresh=0.7):
    if matches is None or base_kp is None or sec_kp is None or len(matches) < 4:
        return None, None, False, 0.0

    base_pts = np.float32([base_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    sec_pts  = np.float32([sec_kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(sec_pts, base_pts, cv2.RANSAC, ransac_thresh)
    if mask is None:
        return H, None, False, 0.0

    inlier_ratio = float(mask.sum()) / float(len(mask))
    is_planar = inlier_ratio > planar_thresh
    logger.info(f"Inlier ratio: {inlier_ratio:.2f} (planar={is_planar})")

    return H, mask, is_planar, inlier_ratio

def save_matches_image(img1, kp1, img2, kp2, matches, mask, out_path, max_draw=200):
    if matches is None or kp1 is None or kp2 is None:
        return

    draw_matches = matches[:max_draw]
    draw_params = dict(
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_DEFAULT
    )
    if mask is not None:
        draw_params["matchesMask"] = mask.ravel().tolist()[:len(draw_matches)]

    vis = cv2.drawMatches(img1, kp1, img2, kp2, draw_matches, None, **draw_params)
    cv2.imwrite(out_path, vis)
