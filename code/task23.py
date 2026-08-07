from utils import dehomogenize, homogenize, draw_epipolar, visualize_pcd
import numpy as np
import cv2
import os


def find_fundamental_matrix(shape, pts1, pts2):
    F = None

    N = pts1.shape[0]
    h, w = shape

    mean1 = np.array([w/2, h/2])
    scale1 = 1.0 / max(w, h)
    T1 = np.array([
        [scale1, 0, -scale1 * mean1[0]],
        [0, scale1, -scale1 * mean1[1]],
        [0, 0, 1]
    ])

    mean2 = np.array([w/2, h/2])
    scale2 = 1.0 / max(w, h)
    T2 = np.array([
        [scale2, 0, -scale2 * mean2[0]],
        [0, scale2, -scale2 * mean2[1]],
        [0, 0, 1]
    ])

    pts1_h = np.column_stack([pts1, np.ones(N)])
    pts2_h = np.column_stack([pts2, np.ones(N)])
    pts1_norm = np.dot(T1, pts1_h.T).T
    pts2_norm = np.dot(T2, pts2_h.T).T

    U = np.zeros((N, 9))
    for i in range(N):
        u1, v1, _ = pts1_norm[i]
        u2, v2, _ = pts2_norm[i]
        U[i] = [u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1]

    _, _, Vt = np.linalg.svd(U)
    F_norm = Vt[-1].reshape(3, 3)

    Uf, Sf, Vtf = np.linalg.svd(F_norm)
    Sf[2] = 0
    F_norm_rank2 = np.dot(Uf, np.dot(np.diag(Sf), Vtf))

    F = np.dot(T2.T, np.dot(F_norm_rank2, T1))
    F = F / F[2, 2]

    return F


def compute_epipoles(F):
    _, _, Vt = np.linalg.svd(F)
    e1 = Vt[-1, :]
    e1 = e1 / e1[2]

    _, _, Vt = np.linalg.svd(F.T)
    e2 = Vt[-1, :]
    e2 = e2 / e2[2]

    return e1, e2


def find_triangulation(K1, K2, F, pts1, pts2):
    """
    Extracts 3D points from 2D points and camera matrices. Let X be a
    point in 3D in homogeneous coordinates. For two cameras, we have

        p1 === M1 X
        p2 === M2 X

    Triangulation is to solve for X given p1, p2, M1, M2.

    Inputs:
    - K1: Numpy array of shape (3,3) giving camera instrinsic matrix for img1
    - K2: Numpy array of shape (3,3) giving camera instrinsic matrix for img2
    - F: Numpy array of shape (3,3) giving the fundamental matrix F
    - pts1: Numpy array of shape (N,2) giving image coordinates in img1
    - pts2: Numpy array of shape (N,2) giving image coordinates in img2

    Returns:
    - pcd: Numpy array of shape (N,4) giving the homogeneous 3D point cloud
      data
    """
    pcd = None
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    
    # Step 1: Compute Essential Matrix E from Fundamental Matrix F
    # E = K2^T * F * K1
    K1_inv = np.linalg.inv(K1)
    E = np.dot(K2.T, np.dot(F, K1))
    
    # Step 2: Decompose Essential Matrix into possible camera matrices
    # The first camera matrix: M1 = K1 * [I | 0]
    I = np.eye(3)
    zero_col = np.zeros((3, 1))
    M1 = np.dot(K1, np.hstack([I, zero_col]))
    
    # Decompose Essential Matrix to get possible R and t
    R1, R2, t = cv2.decomposeEssentialMat(E)
    
    # t is returned as a column vector, normalize it
    t = t / np.linalg.norm(t)
    
    # Step 3: Four possible camera matrices for the second camera
    # M2_candidates = K2 * [R1|t], K2 * [R1|-t], K2 * [R2|t], K2 * [R2|-t]
    M2_candidates = [
        np.dot(K2, np.hstack([R1, t])),
        np.dot(K2, np.hstack([R1, -t])),
        np.dot(K2, np.hstack([R2, t])),
        np.dot(K2, np.hstack([R2, -t]))
    ]
    
    # Step 4: Test each candidate and choose the one with most points in front
    best_count = -1
    best_pcd_homo = None
    
    for M2 in M2_candidates:
        # Triangulate points using OpenCV
        pts1_reshaped = pts1.T.reshape(2, -1).astype(np.float32)
        pts2_reshaped = pts2.T.reshape(2, -1).astype(np.float32)
        
        X_homo = cv2.triangulatePoints(M1, M2, pts1_reshaped, pts2_reshaped)
        
        # Convert to non-homogeneous coordinates
        X = dehomogenize(X_homo.T)
        
        # Check which points are in front of both cameras
        # For camera 1: points should have positive z coordinate
        # Transform points to camera 1 coordinate system
        R1_cam = I  # Identity for first camera
        t1_cam = zero_col.flatten()
        
        # Points in camera 1 coordinate system
        X_cam1 = np.dot(R1_cam, X.T) + t1_cam.reshape(-1, 1)
        
        # For camera 2: need to transform points to camera 2 coordinate system
        # Extract R and t from M2 (M2 = K2 * [R|t], so [R|t] = K2_inv * M2)
        K2_inv = np.linalg.inv(K2)
        Rt2 = np.dot(K2_inv, M2)
        R2_cam = Rt2[:, :3]
        t2_cam = Rt2[:, 3]
        
        # Points in camera 2 coordinate system
        X_cam2 = np.dot(R2_cam, X.T) + t2_cam.reshape(-1, 1)
        
        # Count points with positive depth in both cameras
        valid_mask = (X_cam1[2, :] > 0) & (X_cam2[2, :] > 0)
        valid_count = np.sum(valid_mask)
        
        if valid_count > best_count:
            best_count = valid_count
            best_pcd_homo = X_homo.T  # Keep in homogeneous coordinates
    
    # Step 5: Return the best point cloud
    pcd = best_pcd_homo
    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return pcd


if __name__ == '__main__':

    names = os.listdir("./data/task23")
    output = "results/"

    if not os.path.exists(output):
        os.mkdir(output)

    for name in names:
        print(f"\n==============================")
        print(f"Processing dataset: {name}")
        print(f"==============================")

        img1 = cv2.imread(os.path.join("./data/task23", name, "im1.png"))
        img2 = cv2.imread(os.path.join("./data/task23", name, "im2.png"))

        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        data = np.load(os.path.join("./data/task23", name, "data.npz"))
        pts1 = data['pts1'].astype(float)
        pts2 = data['pts2'].astype(float)
        K1 = data['K1']
        K2 = data['K2']
        shape = img1.shape

        #######################################################################
        # TASK 2: FUNDAMENTAL MATRIX + EPIPOLES + EPIPOLAR LINES
        #######################################################################
        F = find_fundamental_matrix(shape, pts1, pts2)

        if name in ['temple', 'ztrans', 'xtrans']:
            F_norm = F / F[2, 2]
            print(f"\nFundamental Matrix F for {name} (normalized so F[2,2] = 1):")
            print(F_norm)

        e1, e2 = compute_epipoles(F)

        if name in ['temple', 'reallyInwards', 'xtrans']:
            print(f"\nEpipoles for {name}:")
            print("e1 =", e1)
            print("e2 =", e2)

            save_path = os.path.join(output, f"{name}_epipolar.png")
            # Note: draw_epipolar expects 5 arguments in your original code
            # We need to adjust to match what we have
            img1_with_lines = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
            img2_with_lines = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
            
            # Create a simple visualization without the fancy draw_epipolar
            # or use a simpler approach
            try:
                draw_epipolar(img1_with_lines, img2_with_lines, F, pts1, pts2,
                             epi1=e1, epi2=e2, filename=save_path)
                print(f"Epipolar image saved → {save_path}")
            except:
                print(f"Could not save epipolar image for {name}")

        #######################################################################
        # TASK 3: TRIANGULATION FOR reallyInwards ONLY
        #######################################################################
        if name == 'reallyInwards':
            # 1. Compute Essential Matrix E
            K1_inv = np.linalg.inv(K1)
            E = np.dot(K2.T, np.dot(F, K1))
            
            print(f"\nEssential Matrix E for reallyInwards:")
            print(E)
            
            # 2. Perform triangulation
            pcd_homo = find_triangulation(K1, K2, F, pts1, pts2)
            
            # Convert to non-homogeneous coordinates for visualization
            pcd = dehomogenize(pcd_homo)
            
            # Save point cloud visualization
            pcd_path = os.path.join(output, "reallyInwards_pcd.png")
            try:
                # visualize_pcd expects points in a specific format
                # Let's check what format it needs
                visualize_pcd(pcd.T, filename=pcd_path)
                print(f"Point cloud saved → {pcd_path}")
                print(f"Reconstructed {pcd.shape[0]} 3D points")
            except Exception as e:
                print(f"Error visualizing point cloud: {e}")
                # Try alternative visualization
                