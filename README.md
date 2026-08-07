Camera Modelling & Multi-View Geometry

Implementation of core multi-view geometry algorithms from scratch: camera projection matrix estimation, fundamental matrix computation, epipolar geometry, and 3D scene reconstruction via triangulation.

What This Project Does

1. Camera Projection Matrix Estimation (DLT)
Recovers the 3×4 camera projection matrix M that maps 3D world coordinates to 2D image coordinates, using the Direct Linear Transform (DLT) method. Given a set of known 2D-3D point correspondences, the matrix is solved via SVD on the homogeneous linear system, and validated by measuring reprojection error (average pixel error between projected and true 2D points).

2. Fundamental Matrix Estimation (Normalized 8-Point Algorithm)
Computes the fundamental matrix F relating corresponding points between two uncalibrated camera views, using the normalized 8-point algorithm — including coordinate normalization for numerical stability and rank-2 enforcement via SVD.

3. Epipolar Geometry
Derives the epipoles of each image from the fundamental matrix and visualizes epipolar lines across multiple scene configurations (translation and rotation variants: xtrans, ytrans, ztrans, zrtrans, zrtransrot, and more).

4. 3D Reconstruction via Triangulation
Given calibrated intrinsics (K1, K2), computes the essential matrix from the fundamental matrix, decomposes it into candidate rotation/translation pairs, and triangulates 3D points using OpenCV. Disambiguates between the four possible camera pose solutions using a cheirality check (verifying reconstructed points lie in front of both cameras), then outputs a reconstructed 3D point cloud.

Tools & Libraries

Python, NumPy, OpenCV

Results
Camera projection matrix recovered with low average reprojection error (see console output for exact pixel value)
Epipolar lines visualized across 7+ scene configurations
3D point cloud reconstructed from stereo image pairs (reallyInwards dataset)

(Sample outputs in /results: epipolar line visualizations and point cloud reconstruction)