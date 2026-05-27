# Diffusion Karcher Image Denoising

This project explores image and shape denoising using **Diffusion Maps**, **Nyström extension**, and a simplified **Karcher pre-image** reconstruction method.

The main goal is to reconstruct a clean image or shape from a noisy observation by using the geometric structure learned from clean training examples.

The project consists of two experiments:

1. denoising handwritten digit images,
2. denoising synthetic ellipse shapes represented with signed-distance functions.

## Project Overview

The project is inspired by the idea of reconstructing a pre-image from a low-dimensional diffusion map representation.

Instead of denoising directly in pixel space, the method first learns a nonlinear diffusion embedding of clean examples. A noisy input is then mapped into this diffusion space using Nyström extension. The reconstruction is obtained as a weighted combination of nearby clean training examples.

The weights are optimized using projected gradient descent on the probability simplex.

## Motivation

Classical denoising methods often work directly in pixel space. However, pixel-space distances do not always capture the true geometric similarity between images or shapes.

Diffusion Maps provide a way to learn the underlying low-dimensional structure of clean data. This makes them useful for reconstructing noisy samples in a way that respects the learned data manifold.

This project connects:

- numerical linear algebra
- diffusion geometry
- nonlinear dimensionality reduction
- image denoising
- shape analysis
- optimization on the simplex

## Experiments

### 1. Digit Image Denoising

The first notebook applies the method to handwritten digits from `sklearn.datasets.load_digits`.

Each image has size `8 × 8` and is represented as a vector of 64 pixel values. Gaussian noise is added to clean test images, while the clean image is kept hidden during reconstruction and used only for final evaluation.

The method is compared with:

- noisy image without processing,
- PCA reconstruction,
- KNN mean in pixel space,
- Diffusion Maps + Karcher pre-image.

The reconstruction quality is evaluated using:

- MSE,
- PSNR.

For stronger noise levels, the Diffusion + Karcher method improves over the noisy image and performs competitively against PCA and KNN baselines.

Example average PSNR results:

| Noise sigma | Noisy image | PCA | KNN pixels | Diffusion + Karcher |
|---:|---:|---:|---:|---:|
| 0.15 | 18.56 | 19.05 | 17.07 | 18.36 |
| 0.30 | 12.84 | 17.12 | 16.65 | 17.18 |
| 0.45 | 10.19 | 15.77 | 16.23 | 16.35 |

### 2. Shape Denoising with Signed-Distance Functions

The second notebook extends the method from digit images to synthetic geometric shapes.

A dataset of ellipse shapes is generated with different:

- axis lengths,
- rotations,
- translations,
- elongation classes.

The shapes are first aligned using centroid and principal axis alignment. Then each binary mask is converted into a **signed-distance function**.

The signed-distance representation is useful because it describes the geometry of the shape more smoothly than a binary mask.

The method is compared with:

- noisy signed-distance function,
- PCA reconstruction,
- KNN mean in SDF space,
- Diffusion Maps + Karcher pre-image.

The reconstruction quality is evaluated using:

- MSE over signed-distance functions,
- IoU of reconstructed masks,
- Dice score of reconstructed masks.

Example average IoU results:

| Noise sigma | Noisy SDF | PCA | KNN SDF mean | Diffusion + Karcher |
|---:|---:|---:|---:|---:|
| 1.0 | 0.936 | 0.951 | 0.850 | 0.919 |
| 2.5 | 0.765 | 0.949 | 0.835 | 0.917 |
| 4.0 | 0.628 | 0.946 | 0.828 | 0.917 |

The results show that the Diffusion + Karcher method gives stable shape reconstructions across different noise levels. PCA performs very well on this synthetic dataset, while the diffusion-based method remains conceptually useful because it models nonlinear geometric structure.

## Methodology

The general pipeline is:

1. Load or generate clean training data.
2. Add controlled Gaussian noise to test examples.
3. Learn a Diffusion Maps embedding from clean training samples.
4. Map the noisy input into diffusion space using Nyström extension.
5. Find nearest clean neighbors in the diffusion embedding.
6. Reconstruct the pre-image as a weighted Karcher-type mean of neighbors.
7. Optimize reconstruction weights using projected gradient descent.
8. Compare the reconstruction with the hidden clean ground truth.

## Key Concepts

### Diffusion Maps

Diffusion Maps build a graph of similarities between data points using a Gaussian kernel. After normalization, the leading eigenvectors of the Markov operator define a low-dimensional embedding.

This embedding captures the geometry of the data manifold.

### Nyström Extension

Nyström extension is used to map a new noisy sample into the diffusion space without recomputing the full embedding.

The new point is embedded based on its similarity to the clean training samples.

### Karcher Pre-Image

The pre-image problem asks how to reconstruct an object from its low-dimensional embedding.

In this simplified implementation, the Karcher mean is approximated as a convex weighted average of nearest clean examples.

The weights are constrained to be nonnegative and sum to one.

### Signed-Distance Functions

For shape denoising, binary masks are converted into signed-distance functions.

This representation gives a smoother geometric description of the shape boundary and makes reconstruction more stable.

## Repository Structure

```text
.
├── README.md
├── notebooks/
│   ├── digit_denoising_diffusion_maps.ipynb
│   └── shape_denoising_karcher_preimage.ipynb
└── requirements.txt
