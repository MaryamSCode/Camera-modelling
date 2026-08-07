import numpy as np
import utils


def find_projection(pts2d, pts3d):
    """
    Computes camera projection matrix M that goes from world 3D coordinates
    to 2D image coordinates.

    [u v 1]^T === M [x y z 1]^T

    Where (u,v) are the 2D image coordinates and (x,y,z) are the world 3D
    coordinates

    Inputs:
    - pts2d: Numpy array of shape (N,2) giving 2D image coordinates
    - pts3d: Numpy array of shape (N,3) giving 3D world coordinates

    Returns:
    - P: Numpy array of shape (3,4) giving the camera projection matrix P

    """
    M = None
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    
    N = pts2d.shape[0]  
    
    
    A = []
    
    for i in range(N):
        X, Y, Z = pts3d[i]
        u, v = pts2d[i]
        
        
        row1 = [X, Y, Z, 1, 0, 0, 0, 0, -u*X, -u*Y, -u*Z, -u]
       
        row2 = [0, 0, 0, 0, X, Y, Z, 1, -v*X, -v*Y, -v*Z, -v]
        
        A.append(row1)
        A.append(row2)
    
    A = np.array(A)
    
    U, S, Vt = np.linalg.svd(A)
    
    
    m = Vt[-1, :]
    
    
    M = m.reshape(3, 4)
    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return M


if __name__ == '__main__':
    pts2d = np.loadtxt("./data/task1/pts2d.txt")
    pts3d = np.loadtxt("./data/task1/pts3d.txt")

   
    M = find_projection(pts2d, pts3d)
    
   
    print("Projection Matrix M:")
    print(M)
    print()
    
    
    N = pts3d.shape[0]
    
    
    pts3d_homo = np.hstack([pts3d, np.ones((N, 1))])
    
    
    projected_homo = M @ pts3d_homo.T  # Shape: (3, N)
    
    
    projected_cartesian = projected_homo[:2, :] / projected_homo[2, :]
    projected_cartesian = projected_cartesian.T  # Shape: (N, 2)
    
    
    errors = np.linalg.norm(projected_cartesian - pts2d, axis=1)
    avg_error = np.mean(errors)
    
    print(f"Average projection error: {avg_error:.6f} pixels")


