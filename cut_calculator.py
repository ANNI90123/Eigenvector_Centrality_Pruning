import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pruning_data import CutData


def get_numb_cut(p_vec:np.ndarray, percentage_cut:float):
    p_vec_norm = p_vec.copy()/np.sum(p_vec)
    sorted_p_vec_norm = np.flip(np.sort(a=p_vec_norm, axis=0))
    numb_cut = 0
    sum = 0
    for i in range (0, len(sorted_p_vec_norm)):
        if sum < 1 - percentage_cut:
            sum = sum + sorted_p_vec_norm[i]
        else:
            numb_cut = (len(sorted_p_vec_norm)-i)
            break

    return numb_cut



def get_cut_indices(method: int, numb_cut: int, p_vec: np.ndarray):
    """Determines the indicies of the nodes that should be pruned.

    Args:
        method (int): Defines the logic after which the indicies are determied.
                        0: no nodes are pruned
                        1: the least important ones are pruned
                        2: the most important ones are pruned
                        3: random ones are pruned
        numb_cut (int): The number of nodes that should be pruned
        p_vec (np.ndarray): The perronvector, according to which the least and most important nodes are identified

    Returns:
        np.ndarray: Array with the indicies of the nodes that should be pruned
    """
    sorted_p_vec = np.argsort(p_vec)

    cut = []
    match method:
        case 0:
            pass
        case 1:
            cut = sorted_p_vec[0:numb_cut]
        case 2: 
            numb_total = int(sorted_p_vec.shape[0])
            cut = sorted_p_vec[numb_total-numb_cut:numb_total]
        case 3:
            cut = np.random.randint(low=0, high=int(p_vec.shape[0]), size=(numb_cut, ))
            while len(np.unique(cut)) < numb_cut:
                remaining_cut = np.random.randint(low=0, high=int(p_vec.shape[0]), size=((numb_cut - len(np.unique(cut))), ))
                cut = np.concatenate((np.unique(cut), remaining_cut))

    return cut



def cut_from_p_vecs(p_vecs: dict, n_layers: list, cut_data: CutData):
    cuts = {}

    if cut_data.monotony:
        cuts = monotony_cut(p_vecs=p_vecs, method=cut_data.method, n_layers = n_layers)

    else: 
        for nl in n_layers: 

            if isinstance(p_vecs[nl], dict):
                cuts[nl] = two_vec_cut(p_vec_l=p_vecs[nl]["l"], p_vec_r=p_vecs[nl]["r"], percentage=cut_data.percentage, method=cut_data.method)

            else: 
                cuts[nl] = normal_cut(p_vec=p_vecs[nl], percentage=cut_data.percentage, method=cut_data.method)

    return cuts


def normal_cut(p_vec: np.ndarray, percentage: float, method: int):
    numb_cut = get_numb_cut(p_vec=p_vec, percentage_cut=percentage)
    print(numb_cut)
    cut = get_cut_indices(method=method, numb_cut=numb_cut, p_vec=p_vec)
    return cut

def two_vec_cut(p_vec_l: np.ndarray, p_vec_r: np.ndarray, percentage: float, method: int):
    numb_cut_r = get_numb_cut(p_vec=p_vec_r, percentage_cut=percentage)
    numb_cut_c = get_numb_cut(p_vec=p_vec_l, percentage_cut=percentage)
    numb_cut = np.min(a = [numb_cut_c, numb_cut_r])

    cut = []
    percentage_copy = percentage
    while len(cut) < numb_cut:
        cut_l = normal_cut(p_vecs=p_vec_l, percentage=percentage_copy, method=method)
        cut_r = normal_cut(p_vecs=p_vec_r, percentage=percentage_copy, method=method)
        percentage_copy -=0.05

        cut = cut_r[np.isin(cut_r, cut_l)]

    cut = cut[0:numb_cut]
    return cut


def monotony_cut(p_vecs: dict, method: int, n_layers: list):
    sorted_p_vecs = p_vecs.copy()
    for nl,p_vec in p_vecs.items():
        sorted_p_vecs[nl] = np.flip(np.sort(a=p_vecs[nl], axis=0))

    cuts = {}
    for nl in n_layers:
        next_value = sorted_p_vecs[nl+1][0]
        numb_cut = 0
        layer = nl
        length = int(p_vecs[layer].shape[0]) - 1
        while sorted_p_vecs[layer][length - numb_cut] < next_value:
            numb_cut +=1
            if numb_cut > length:
                cuts[layer] = get_cut_indices(method=method, numb_cut=length, p_vec=p_vecs[layer])
                numb_cut = 0
                layer -= 1 
                length = int(p_vecs[layer].shape[0]) - 1

        cuts[layer] = get_cut_indices(method=method, numb_cut=numb_cut, p_vec=p_vecs[layer])

    return cuts



