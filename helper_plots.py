import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import h5py
import scienceplots


plt.style.use(['science', 'pgf'])
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", # or "xelatex", "lualatex"
    "text.usetex": True, 
    "pgf.rcfonts": False,        
    "axes.labelsize": 10,        
    "font.size": 10,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

fig, ax = plt.subplots(figsize=(3.2, 2.1))

def save_plot(filename:str, plot):
    plot.savefig(filename)



def acc_density_comparison(hue:str, filename:str, labels:dict, legend:bool, title:str, size: float, clip:bool, legend_dist:float):

    data = pd.read_csv(filepath_or_buffer=filename)
    if clip:
        g = sns.displot(data=data, x="acc_rel_error",kind="kde", hue_order=labels.keys(), hue=hue, palette=plt.rcParams['axes.prop_cycle'].by_key()['color'], height=size, aspect=1.0, legend=legend, clip=(0.0, 1.0))
    else:
        g = sns.displot(data=data, x="acc_rel_error",kind="kde", hue_order=labels.keys(), hue=hue, palette=plt.rcParams['axes.prop_cycle'].by_key()['color'], height=size, aspect=1.0, legend=legend)
    g.set_axis_labels("Relatvive accuracy error", "Density")

    # change linestlye
    lss = ['-', '--', '-.', ':']
    axes = g.axes.flat
    for ax in axes:
        for line, ls in zip(ax.lines[::-1], lss):
            line.set_linestyle(ls)

    if legend:
        # change legend title and labels
        g._legend.set_title(title)
        for text, new_label in zip(g._legend.texts, labels.values()):
            text.set_text(new_label)

        # change linestyle in labels
        handles = g._legend.legend_handles
        for handle, ls in zip(handles, lss):
            handle.set_ls(ls)

        sns.move_legend(g, "center left", bbox_to_anchor=(legend_dist, 0.5))

    return g.figure



def acc_numbers_comparison(name_comp:str, numb_versions:int, filename:str):
    data = pd.read_csv(filepath_or_buffer=filename)

    values = data[name_comp].values

    tupels = values.reshape(-1, numb_versions)

    numbers = {}
    for i in range(numb_versions):
        numbers[i] = 0

    for i in range(tupels.shape[0]):
        winner = np.argmin(tupels[i])
        numbers[int(winner)] += 1

    return numbers



def acc_against_size(filename, comparison: bool, hue:str, x: str, x_label, legend:bool, height: float, width: float, hue_labels:dict, title):

    data = pd.read_csv(filepath_or_buffer=filename)

    data['size_rel_reduction'] = data['size_rel_reduction'].round(2)

    fig, ax = plt.subplots(figsize=(width, height))

    if comparison:
        ax = sns.lineplot(data=data, x=x, y="acc_rel_error", palette=plt.rcParams['axes.prop_cycle'].by_key()['color'], hue= hue, hue_order=hue_labels.keys() , style=hue, errorbar=None, legend=legend)
        if legend:
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles=handles, labels=hue_labels.values(), title=title)
            sns.move_legend(ax, "center left", bbox_to_anchor=(1.0, 0.5))
    else:
        ax = sns.lineplot(data=data, x=x, y="acc_rel_error", palette=plt.rcParams['axes.prop_cycle'].by_key()['color'], errorbar=None, legend=False)

    ax.set_xlabel(x_label)
    ax.set_ylabel("Relative accuracy error")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(0.0, 1.0)
    ax.invert_yaxis()


    return ax.get_figure()


# def plot_p_vec(p_vec: np.ndarray, n_layer_sizes:list):

#     ax = sns.lineplot()
#     sorted_p_vec = p_vec.copy()
#     pos = 0
#     for nls in n_layer_sizes:
#         sorted_p_vec[pos:pos + nls] = np.flip(np.sort(a=p_vec[pos:pos+nls], axis=0))
#         pos += nls
#         ax.axvline(x=pos, color='g', linestyle='--', linewidth=1, label=str(pos))




def plot_p_vec(filename:str, sorting_row:int, height:float, width:float, legend:bool, hue_labels: list, title: str):

    names = filename.split(".")[0]
    layer_str = names.split("__")[1]
    layers = layer_str.split("_")
    for i in range(len(layers)):
        layers[i] = int(layers[i])

    sum =0
    for l in layers:
        sum += int(l)

    with h5py.File(filename, "r") as f:
        A = np.zeros((len(list(f.keys())), sum+1))
        j = 0
        for i in list(f.keys()):
            dset = f[i]
            a = np.zeros((sum+1, ))
            a[0] = int(float(i)*1000)
            a[1:] = dset[:].T
            # print(a)
            A[j, :] = a
            j+=1

    pos = 0
    argsorted = np.zeros((sum), dtype=int)
    for l in layers:
        argsorted[pos:(pos+l)] = (np.flip(np.argsort(A[sorting_row, pos+1:pos+1+l]))) + pos
        pos += l

    order = np.zeros(shape=(sum), dtype=int)
    k = 0
    for i in argsorted:
        order[i] = k
        k+=1


    columns = ["method"] + order.tolist()
    df = pd.DataFrame(data=A, columns=columns)
    df_new = df.melt(id_vars=["method"], var_name="Number of nodes in the network", value_name="Centrality scores")


    fig, ax = plt.subplots(figsize=(width,height))
    ax = sns.lineplot(data=df_new, x="Number of nodes in the network", y = "Centrality scores", hue="method", palette=plt.rcParams['axes.prop_cycle'].by_key()['color'], style="method", legend=legend)
    
    x = 0
    for i in range(len(layers)-1):
        x += layers[i]
        ax.axvline(x=x, color='black', linestyle=':', linewidth=1)


    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles=handles, labels=hue_labels, title=title)

        sns.move_legend(ax, "lower center", bbox_to_anchor=(0.5, 1.0))
        # sns.move_legend(ax, "center left", bbox_to_anchor=(1.0, 0.5))

    return ax.get_figure()

