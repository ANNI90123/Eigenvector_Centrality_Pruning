import numpy as np
import csv
import h5py


def save_res_validity(seed:int, globally: bool,  percentage:int, method:int, res_unpruned, res_pruned, filename:str,):

    res = dict(seed = seed,
               globally = globally,
               percentage= percentage,
               method = method,
               acc = res_pruned[1],
               acc_abs_error = (res_unpruned[1]-res_pruned[1]),
               acc_rel_error = ((res_unpruned[1]-res_pruned[1]) / res_unpruned[1]),
               loss = res_pruned[0], 
               loss_abs_error = (res_pruned[0]-res_unpruned[0]),
               loss_rel_error = ((res_pruned[0]-res_unpruned[0]) / res_unpruned[1]), 
               f1 = res_pruned[4], 
               f1_abs_error = (res_unpruned[4]-res_pruned[4]),
               f1_rel_error = ((res_unpruned[4]-res_pruned[4]) / res_unpruned[4]),
               size = res_pruned[5],
               size_abs_reduction = (res_unpruned[5]-res_pruned[5]),
               size_rel_reduction = ((res_unpruned[5]-res_pruned[5]) / res_unpruned[5])
               )
    
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "globally", "percentage", "method", "acc", "acc_abs_error", "acc_rel_error", "loss", "loss_abs_error", "loss_rel_error", "f1", "f1_abs_error", "f1_rel_error", "size", "size_abs_reduction", "size_rel_reduction"])
        writer.writerow(res)


def save_res_percentage(seed:int, percentage:int, res_unpruned, res_pruned, filename:str,):

    res = dict(seed = seed,
               percentage= percentage,
               acc = res_pruned[1],
               acc_abs_error = (res_unpruned[1]-res_pruned[1]),
               acc_rel_error = ((res_unpruned[1]-res_pruned[1]) / res_unpruned[1]),
               loss = res_pruned[0], 
               loss_abs_error = (res_pruned[0]-res_unpruned[0]),
               loss_rel_error = ((res_pruned[0]-res_unpruned[0]) / res_unpruned[1]), 
               f1 = res_pruned[4], 
               f1_abs_error = (res_unpruned[4]-res_pruned[4]),
               f1_rel_error = ((res_unpruned[4]-res_pruned[4]) / res_unpruned[4]),
               size = res_pruned[5],
               size_abs_reduction = (res_unpruned[5]-res_pruned[5]),
               size_rel_reduction = ((res_unpruned[5]-res_pruned[5]) / res_unpruned[5])
               )
    
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "percentage", "acc", "acc_abs_error", "acc_rel_error", "loss", "loss_abs_error", "loss_rel_error", "f1", "f1_abs_error", "f1_rel_error", "size", "size_abs_reduction", "size_rel_reduction"])
        writer.writerow(res)


def save_res_scope(seed:int, globally:bool, percentage:int, res_unpruned, res_pruned, filename:str,):

    res = dict(seed = seed,
               globally = globally,
               percentage= percentage,
               acc = res_pruned[1],
               acc_abs_error = (res_unpruned[1]-res_pruned[1]),
               acc_rel_error = ((res_unpruned[1]-res_pruned[1]) / res_unpruned[1]),
               loss = res_pruned[0], 
               loss_abs_error = (res_pruned[0]-res_unpruned[0]),
               loss_rel_error = ((res_pruned[0]-res_unpruned[0]) / res_unpruned[1]), 
               f1 = res_pruned[4], 
               f1_abs_error = (res_unpruned[4]-res_pruned[4]),
               f1_rel_error = ((res_unpruned[4]-res_pruned[4]) / res_unpruned[4]),
               size = res_pruned[5],
               size_abs_reduction = (res_unpruned[5]-res_pruned[5]),
               size_rel_reduction = ((res_unpruned[5]-res_pruned[5]) / res_unpruned[5])
               )
    
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "globally", "percentage", "acc", "acc_abs_error", "acc_rel_error", "loss", "loss_abs_error", "loss_rel_error", "f1", "f1_abs_error", "f1_rel_error", "size", "size_abs_reduction", "size_rel_reduction"])
        writer.writerow(res)


def save_res_schedule(seed:int, iterations:bool, percentage:int, res_unpruned, res_pruned, filename:str,):

    res = dict(seed = seed,
               iterations = iterations,
               percentage= percentage,
               acc = res_pruned[1],
               acc_abs_error = (res_unpruned[1]-res_pruned[1]),
               acc_rel_error = ((res_unpruned[1]-res_pruned[1]) / res_unpruned[1]),
               loss = res_pruned[0], 
               loss_abs_error = (res_pruned[0]-res_unpruned[0]),
               loss_rel_error = ((res_pruned[0]-res_unpruned[0]) / res_unpruned[1]), 
               f1 = res_pruned[4], 
               f1_abs_error = (res_unpruned[4]-res_pruned[4]),
               f1_rel_error = ((res_unpruned[4]-res_pruned[4]) / res_unpruned[4]),
               size = res_pruned[5],
               size_abs_reduction = (res_unpruned[5]-res_pruned[5]),
               size_rel_reduction = ((res_unpruned[5]-res_pruned[5]) / res_unpruned[5])
               )
    
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "iterations", "percentage", "acc", "acc_abs_error", "acc_rel_error", "loss", "loss_abs_error", "loss_rel_error", "f1", "f1_abs_error", "f1_rel_error", "size", "size_abs_reduction", "size_rel_reduction"])
        writer.writerow(res)


def save_res_layers(seed:int, layers:bool, percentage:int, res_unpruned, res_pruned, filename:str,):

    res = dict(seed = seed,
               layers = layers,
               percentage= percentage,
               acc = res_pruned[1],
               acc_abs_error = (res_unpruned[1]-res_pruned[1]),
               acc_rel_error = ((res_unpruned[1]-res_pruned[1]) / res_unpruned[1]),
               loss = res_pruned[0], 
               loss_abs_error = (res_pruned[0]-res_unpruned[0]),
               loss_rel_error = ((res_pruned[0]-res_unpruned[0]) / res_unpruned[1]), 
               f1 = res_pruned[4], 
               f1_abs_error = (res_unpruned[4]-res_pruned[4]),
               f1_rel_error = ((res_unpruned[4]-res_pruned[4]) / res_unpruned[4]),
               size = res_pruned[5],
               size_abs_reduction = (res_unpruned[5]-res_pruned[5]),
               size_rel_reduction = ((res_unpruned[5]-res_pruned[5]) / res_unpruned[5])
               )
    
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "layers", "percentage", "acc", "acc_abs_error", "acc_rel_error", "loss", "loss_abs_error", "loss_rel_error", "f1", "f1_abs_error", "f1_rel_error", "size", "size_abs_reduction", "size_rel_reduction"])
        writer.writerow(res)

def save_res_prim(seed:int, f_and_b:bool, globally: bool, percentage:int, res_unpruned, res_pruned, filename:str):

    res = dict(seed = seed,
               f_and_b = f_and_b,
               globally = globally,
               percentage= percentage,
               acc = res_pruned[1],
               acc_abs_error = (res_unpruned[1]-res_pruned[1]),
               acc_rel_error = ((res_unpruned[1]-res_pruned[1]) / res_unpruned[1]),
               loss = res_pruned[0], 
               loss_abs_error = (res_pruned[0]-res_unpruned[0]),
               loss_rel_error = ((res_pruned[0]-res_unpruned[0]) / res_unpruned[1]), 
               f1 = res_pruned[4], 
               f1_abs_error = (res_unpruned[4]-res_pruned[4]),
               f1_rel_error = ((res_unpruned[4]-res_pruned[4]) / res_unpruned[4]),
               size = res_pruned[5],
               size_abs_reduction = (res_unpruned[5]-res_pruned[5]),
               size_rel_reduction = ((res_unpruned[5]-res_pruned[5]) / res_unpruned[5])
               )
    
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "f_and_b", "globally", "percentage", "acc", "acc_abs_error", "acc_rel_error", "loss", "loss_abs_error", "loss_rel_error", "f1", "f1_abs_error", "f1_rel_error", "size", "size_abs_reduction", "size_rel_reduction"])
        writer.writerow(res)


def save_res_nonneg(seed:int, magnitude:bool, globally: bool, percentage:int, connections:bool,  res_unpruned, res_pruned, filename:str):

    res = dict(seed = seed,
               magnitude = magnitude,
               globally = globally,
               percentage= percentage,
               connections = connections,
               acc = res_pruned[1],
               acc_abs_error = (res_unpruned[1]-res_pruned[1]),
               acc_rel_error = ((res_unpruned[1]-res_pruned[1]) / res_unpruned[1]),
               loss = res_pruned[0], 
               loss_abs_error = (res_pruned[0]-res_unpruned[0]),
               loss_rel_error = ((res_pruned[0]-res_unpruned[0]) / res_unpruned[1]), 
               f1 = res_pruned[4], 
               f1_abs_error = (res_unpruned[4]-res_pruned[4]),
               f1_rel_error = ((res_unpruned[4]-res_pruned[4]) / res_unpruned[4]),
               size = res_pruned[5],
               size_abs_reduction = (res_unpruned[5]-res_pruned[5]),
               size_rel_reduction = ((res_unpruned[5]-res_pruned[5]) / res_unpruned[5])
               )
    
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "magnitude", "globally", "percentage", "connections", "acc", "acc_abs_error", "acc_rel_error", "loss", "loss_abs_error", "loss_rel_error", "f1", "f1_abs_error", "f1_rel_error", "size", "size_abs_reduction", "size_rel_reduction"])
        writer.writerow(res)






def save_sorted_p_vec(filename: str, seed:int, p_vec :np.ndarray, dimensions: list):

    sorted_p_vec = p_vec.copy()

    pos = 0

    for dim in dimensions:
            p_vec_interest = p_vec[pos:pos + dim]
            sorted_p_vec[pos:pos + dim] = np.flip(np.sort(a=p_vec_interest, axis=0))
            pos += dim

    print(sorted_p_vec)

    try:
        with h5py.File(filename, "a") as f:
            f.create_dataset(str(seed), data=sorted_p_vec)
    except:
        print(f"p_vec for the seed {seed} already was saved")


def save_p_vec(filename: str, seed:int, p_vec :np.ndarray):
    # try:
    with h5py.File(filename, "a") as f:
        f.create_dataset(str(seed), data=p_vec)
    # except:
    #     print(f"p_vec for the seed {seed} already was saved")




