import numpy as np
import reshaper
from pruning_data import ReshapeData



def calculate_right_p_vec(M: np.ndarray):
    """Calculates the right perron vector of the given matrix M

    Args:
        M (np.ndarray): Matrix for which the perron vector is calculated for

    Returns:
        np.ndarray: The right perron vector
    """

    eig_val, eig_vec = np.linalg.eig(M.T)

    # search for the index of the eigenvalue with biggest absolute value, this is the perron eigenvalue
    p_val_index = np.argmax(np.abs(eig_val))

    # take the vector corresponding to the perron eigenvalue, this is the perron vector
    right_p_vec = eig_vec[:,p_val_index]

    # in case the entries are negative, scale the perron vector with -1
    if right_p_vec[0]<0:
        # print("perron vec was given with all negative values")
        right_p_vec = right_p_vec * -1
    
    return right_p_vec






def calculate_right_p_vec_poweriteration(M:np.ndarray, threshold: float):
    k = 0
    p_vec_k_1 = np.ones(shape=(int(M.shape[0]), ))
    p_vec_k = np.matmul(M.T, p_vec_k_1)
    print(p_vec_k.shape)
    while np.linalg.norm(p_vec_k - p_vec_k_1) > threshold:
        k +=1
        p_vec_k_1 = p_vec_k
        p_vec_k = np.matmul(M.T, p_vec_k_1)
        i = np.argmax(p_vec_k)
        p_vec_k = p_vec_k * 1/p_vec_k[i]

        print(p_vec_k)

    p_vec_k = p_vec_k * 1/np.linalg.norm(p_vec_k)
    print(k)
    
    return p_vec_k


def p_vec_from_Ms(Ms: dict, reshape_data: ReshapeData):
    A = reshaper.reshape_matricies(Ms=Ms, absolute=reshape_data.absolute, transpose=reshape_data.transposed, t = reshape_data.t)
    right_p_vec = calculate_right_p_vec(A)
    # right_p_vec_it = calculate_right_p_vec_poweriteration(A, 0.01)

    return right_p_vec