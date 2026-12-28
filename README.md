# Automatic 2D Image Mosaicing

**Computer Vision Project — Image Stitching and Panorama Generation**

## Overview

This project implements an automatic 2D image mosaicing system using Python and OpenCV. The goal is to combine multiple overlapping images into a single panoramic image by detecting common visual features, estimating geometric transformations, and blending images together.

The system uses **SIFT (Scale-Invariant Feature Transform)** for feature detection and description, **Brute-Force Matching (BFMatcher)** for feature correspondence, and **RANSAC** for homography estimation.

It also includes an automatic fallback mechanism using OpenCV's built-in Stitcher when the homography-based approach is not suitable for a particular scene.

The project was tested on real-world images captured in Verona, Italy.

## Features

- Automatic image loading and categorization based on filename prefixes.
- Image resizing to reduce computation time and memory usage.
- Feature detection and description using SIFT.
- Feature matching using BFMatcher with L2 distance and cross-check.
- Homography estimation using RANSAC.
- Planarity detection based on the RANSAC inlier ratio.
- Perspective transformation using `cv2.warpPerspective()`.
- Gaussian feathering for smooth image blending.
- Automatic fallback to OpenCV Stitcher for difficult or non-planar scenes.
- Panorama generation, saving, and visualization.
- Error handling and memory management.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3 | Main programming language |
| OpenCV | Image processing and stitching |
| NumPy | Matrix operations and numerical computation |
| SIFT | Feature detection and description |
| BFMatcher | Feature matching |
| RANSAC | Homography estimation and outlier rejection |
| Matplotlib | Visualization |
| IPython | Displaying results in notebooks |

## How the System Works

The project follows a seven-stage image mosaicing pipeline.

### 1. Image Loading

Images are read from the input directory and grouped according to their filename prefixes. Images belonging to the same category are processed together.

### 2. Image Preprocessing

Images are resized while preserving their aspect ratio.

- Input images are resized to a maximum dimension of 1200 pixels.
- The final panorama is limited to a maximum dimension of 2000 pixels.

This reduces memory consumption and improves processing performance.

### 3. Feature Detection Using SIFT

SIFT detects distinctive points (keypoints) in images, such as corners and edges, and computes descriptors for these points.

These descriptors help identify common features between overlapping images, even when there are differences in scale or rotation.

### 4. Feature Matching Using BFMatcher

The Brute-Force Matcher compares SIFT descriptors between two images.

The system uses:
- `cv2.NORM_L2` to calculate descriptor distances.
- Cross-checking to eliminate inconsistent matches.
- Sorting by ascending distance to process the most reliable matches first.

### 5. Homography Estimation Using RANSAC

RANSAC estimates a 3×3 homography matrix that describes the perspective transformation between two images.

It identifies reliable matches (inliers) and rejects incorrect matches (outliers).

The inlier ratio is calculated as:

`inlier_ratio = number_of_inliers / total_number_of_matches`

The project uses a threshold of 0.7:

- Inlier ratio greater than 0.7: use the custom homography-based pipeline.
- Inlier ratio less than or equal to 0.7: use the OpenCV Stitcher fallback.

### 6. Image Warping and Blending

The secondary image is transformed using `cv2.warpPerspective()`.

A new canvas is calculated to accommodate both images without clipping.

Gaussian feathering is then applied to create a smooth transition between overlapping regions and reduce visible stitching seams.

The blending formula is:

`output = warped_secondary × (1 - mask) + base × mask`

The mask is softened using Gaussian blur with σ = 10.

### 7. Panorama Output

The final stitched panorama is saved as a PNG image:

`Stitched_Panorama_<category>.png`

The result is also displayed in the Jupyter Notebook. Garbage collection is used after each composite to release memory.

## OpenCV Stitcher Fallback

Not all scenes can be accurately represented using a single homography transformation.

For scenes with significant depth variation, perspective distortion, or insufficient reliable feature matches, the system automatically uses:

`cv2.Stitcher_create()`

The OpenCV Stitcher provides a more robust stitching approach using techniques such as bundle adjustment and multi-band blending.

This fallback improves the reliability of the system when processing challenging real-world scenes.

## Project Results

The system was tested on seven real-world image categories captured in Verona, Italy.

| Image Category | Observed Inlier Ratio | Final Method | Quality |
|---|---:|---|---|
| Building | 0.46 | OpenCV Stitcher | Good |
| Centro | 0.48 (second pair) | OpenCV Stitcher | Good |
| Church | 0.01 | OpenCV Stitcher | Good |
| Hotels | 0.59 (second pair) | OpenCV Stitcher | Excellent |
| Lab | 0.02 | OpenCV Stitcher | Good |
| Stazione | 0.05 | OpenCV Stitcher | Good |
| Unicredit | 0.03 | OpenCV Stitcher | Good |
| Unilab | 0.62 | OpenCV Stitcher | Good |

**Key observations:**

- All seven image categories produced final panoramas.
- The OpenCV Stitcher fallback was used for all seven final results.
- The first image pair in the Hotels category achieved an inlier ratio of 0.76, successfully passing the 0.7 planarity threshold.
- Low-overlap scenes, such as Church and Lab, produced very low inlier ratios.
- The OpenCV Stitcher handled difficult scenes and produced coherent panoramic images.

## Error Handling and Robustness

The system includes several safeguards:

- Checks for `None` values before processing.
- OpenCV exception handling.
- Minimum of four matches required for homography estimation.
- NaN and infinity checks for projected coordinates.
- Structured logging with timestamps.
- Garbage collection to manage memory.
- Automatic fallback when homography estimation fails or the scene is classified as non-planar.

## Limitations and Future Improvements

### Current Limitations

- Gaussian blending uses a fixed sigma value of 10.
- Sequential stitching may accumulate geometric drift.
- No exposure compensation is implemented.
- The RANSAC inlier ratio threshold is fixed at 0.7.
- The custom homography pipeline is not suitable for every non-planar scene.

### Future Improvements

- Implement multi-band blending using Laplacian pyramids.
- Add exposure compensation to reduce brightness differences.
- Implement global bundle adjustment to reduce geometric errors.
- Explore cylindrical and spherical projections for wide-angle panoramas.
- Use GPU acceleration with OpenCV CUDA modules.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_REPOSITORY_NAME
```

### 2. Install Dependencies

```bash
pip install opencv-python numpy matplotlib ipython
```

### 3. Prepare the Input Images

Create an input folder containing overlapping images.

Images should follow a naming convention consisting of a category prefix and a numeric index.

Example:

```text
images/
├── scene1.jpg
├── scene2.jpg
├── rooftop1.png
└── rooftop2.png
```

Images with the same prefix are grouped and stitched together.

### 4. Run the Project

The main entry point is:

```python
main("images")
```

Run this function from the project notebook or Python module where `main()` is defined.

### 5. View the Results

The generated panoramas are saved as:

```text
Stitched_Panorama_<category>.png
```

## Project Objectives

The main objective of this project is to study and implement automatic image mosaicing techniques and understand how feature detection, feature matching, homography estimation, image warping, and blending work together to generate panoramic images.

The project also demonstrates the importance of handling non-planar scenes and challenging image conditions through an automatic fallback mechanism.

---

**Project Area:** Computer Vision

**Programming Language:** Python 3

**Location of Experiments:** Verona, Italy
