Camera Geometry Project
This project implements camera geometry algorithms including projection matrix estimation, fundamental matrix computation, and 3D point triangulation from 2D image correspondences.

Task 1: Projection Matrix Estimation
Overview
Estimates a 3×4 camera projection matrix M that maps 3D world coordinates to 2D image coordinates using point correspondences.

Implementation
File: task1.py

Function: find_projection(pts2d, pts3d)

Method:

Uses linear least squares to solve for M

Sets up equations from the projection constraint: p = MX

Solves using Singular Value Decomposition (SVD)

Task 2: Fundamental Matrix Estimation
Overview
Implements the eight-point algorithm to compute the fundamental matrix F relating two images.

Implementation
File: task23.py

Function: find_fundamental_matrix(shape, pts1, pts2)

Algorithm Steps:

Normalization: Center and scale points for numerical stability

Constraint Matrix: Build the U matrix for homogeneous least squares

SVD Solution: Find null space to get initial F

Rank Enforcement: Force F to rank 2 (essential property)

Denormalization: Transform back to original coordinates

Additional Functions:

compute_epipoles(F): Computes epipoles as nullspaces of F

find_triangulation(K1, K2, F, pts1, pts2): Performs 3D point triangulation


Task 3: Triangulation and Essential Matrix
Overview
Performs 3D reconstruction from 2D point correspondences using camera matrices.

Implementation
Essential Matrix Computation:

E
=
K
2
T
F
K
1
E=K 
2
T
​
 FK 
1
​
 
Where E is the essential matrix, F is the fundamental matrix, and K₁, K₂ are camera intrinsics.

Triangulation Process:

Compute Essential Matrix E from F

Decompose E into possible camera poses (R, t)

Test four possible camera matrix configurations

Select configuration with most points in front of both cameras

Triangulate using cv2.triangulatePoints