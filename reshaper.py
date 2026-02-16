import numpy as np


def reshape_matricies(Ms: dict, absolute:bool, transpose:bool, t:float):
    sum = Ms[list(Ms.keys())[0]].shape[0]
    for l in Ms:
        sum += int(Ms[l].shape[1])
        # Ms[l] = Ms[l].T
    pre_A = np.zeros(shape=(sum, sum))
    x_pos = int(Ms[list(Ms.keys())[0]].shape[0])
    y_pos = 0
    for w in Ms.values():
        W_shape0 = int(w.shape[0])
        W_shape1 = int(w.shape[1])
        if absolute:
            W = np.abs(w).copy()
        else:
            abs_of_smalles_val = abs(np.min([np.min(w), 0]))
            print(np.min(w))
            W = w.copy() + (abs_of_smalles_val * np.ones((W_shape0, W_shape1)))

        if transpose:
            pre_A[y_pos : y_pos+W_shape0, x_pos : x_pos+W_shape1] = W
            pre_A[y_pos+W_shape0:y_pos+W_shape0+W_shape1, x_pos-W_shape0: x_pos] = W.T
        else:
            pre_A[y_pos : y_pos+W_shape0, x_pos : x_pos+W_shape1] = W
        
        y_pos+=int(W_shape0)
        x_pos+=int(W_shape1)
    
    A = pre_A + (t * np.ones((int(pre_A.shape[0]), int(pre_A.shape[1]))))
    return A