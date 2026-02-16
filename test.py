import os 
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np

from model import Model
import helper_model
import pruning_data
import helper_plots


# seeds = []
# for i in range(5):
#     s = int(np.random.rand() * 2000000000)
#     seeds.append(s)

seeds = [734161303, 1485627150, 1681610514, 1070649858, 1354090778]



def initialise_model(seed, model_id):
    tf.config.experimental.enable_op_determinism()
    tf.random.set_seed(seed)

    # loading data
    # --------------------------------------------------------------------------------
    mnist = tf.keras.datasets.mnist
    f_mnist = tf.keras.datasets.fashion_mnist

    (x_train, y_train),(x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    num_classes = 10
    y_train_batches = tf.keras.utils.to_categorical(y_train, num_classes)
    y_test_batches = tf.keras.utils.to_categorical(y_test, num_classes)

    # define the model
    # -------------------------------------------------------------------------------
    
    match model_id:
        case 'LeNet':
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(300, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
        case '32-64-128':
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(32, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(64, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(128, activation='relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
        case '100-300':
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(300, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
        case '100-100':
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
        case '100-100-100':
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
        case '100-100-100-100':
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
        case '128-64-32':
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(128, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(64, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(32, activation='relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
        case '256-128-64':
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(256, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(128, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(64, activation='relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
        case _:
            m = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)), 
                tf.keras.layers.Dense(300, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(100, activation= 'relu', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False),
                tf.keras.layers.Dense(10, activation= 'softmax', kernel_initializer = tf.keras.initializers.GlorotUniform(seed=seed), use_bias=False)
            ])
            

    # training the model
    # -------------------------------------------------------------------------------

    m.compile(optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy', 'precision', 'recall', tf.keras.metrics.F1Score(average='macro',name='f1_score')])
    
    mod = Model(tfmodel=m, seed=seed, x_train=x_train, y_train=y_train_batches, x_test=x_test, y_test=y_test_batches)

    return mod
    



def run_without_save(model:str, seed, layers:list):
    mod = initialise_model(seed=seed, model_id=model)

    mod.train()

    res_unpruned = mod.eval()

    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")
    new_mod = mod.prune(n_layers=layers, pruning_data=pruning_d)
    res = new_mod.eval()



def run_most_least_random(seeds: list):

    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")

    for s in seeds:
        mod = initialise_model(seed=s, model_id='LeNet')
        mod.train()
        res_unpruned = mod.eval()
        for globally in (True, False):
            for percentage in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                for method in (1, 2, 3):

                    pd = pruning_d.copy()
                    pd.matrix_data.globally = globally
                    pd.cut_data.percentage = percentage
                    pd.cut_data.method = method

                    pd_retain = pd.copy()
                    pd_retain.retraining = False
                    new_mod_retain = mod.prune(n_layers=[2, 3], pruning_data=pd_retain)
                    res_retain = new_mod_retain.eval()
                    helper_model.save_res_validity(seed=s, globally=globally, percentage=percentage, method=method, res_unpruned=res_unpruned, res_pruned=res_retain, filename="data_LeNet/criterion/validity_criterion.csv")


                    pd_finetune = pd.copy()
                    new_mod_finetune = mod.prune(n_layers=[2, 3], pruning_data=pd_finetune)
                    res_finetune = new_mod_finetune.eval()
                    helper_model.save_res_validity(seed=s, globally=globally, percentage=percentage, method=method, res_unpruned=res_unpruned, res_pruned=res_finetune, filename="data_LeNet/post_pruning/validity_finetune.csv")


                    pd_reset = pd.copy()
                    pd_reset.initialisation = "reset"
                    new_mod_reset = mod.prune(n_layers=[2, 3], pruning_data=pd_reset)
                    res_reset = new_mod_reset.eval()
                    helper_model.save_res_validity(seed=s, globally=globally, percentage=percentage, method=method, res_unpruned=res_unpruned, res_pruned=res_reset, filename="data_LeNet/post_pruning/validity_reset.csv")


                    pd_random = pd.copy()
                    pd_random.initialisation = "random"
                    new_mod_random = mod.prune(n_layers=[2, 3], pruning_data=pd_random)
                    res_random = new_mod_random.eval()
                    helper_model.save_res_validity(seed=s, globally=globally, percentage=percentage, method=method, res_unpruned=res_unpruned, res_pruned=res_random, filename="data_LeNet/post_pruning/validity_random.csv")






def run_positivity(seeds:list):

    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")

    for s in seeds:
        mod = initialise_model(seed=s, model_id='LeNet')
        mod.train()
        res_unpruned = mod.eval()

        for connections in (True, False):
            for globally in (True, False):
                for percentage in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                    for pos in (True, False):

                        pd_pos = pruning_d.copy()
                        pd_pos.matrix_data.globally = globally
                        pd_pos.cut_data.percentage = percentage
                        pd_pos.reshape_data.transposed = connections
                        pd_pos.reshape_data.absolute = pos

                        new_mod_pos = mod.prune(n_layers=[2, 3], pruning_data=pd_pos)
                        res_pos = new_mod_pos.eval()
                        helper_model.save_res_nonneg(seed=s, magnitude=pos, globally=globally, percentage=percentage, connections=connections, res_unpruned=res_unpruned, res_pruned=res_pos, filename="data_LeNet/nonnegativity/density_nonneg.csv")


def run_weightarrangement(seeds:list):

    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")

    for s in seeds:
        mod = initialise_model(seed=s, model_id='LeNet')
        mod.train()
        res_unpruned = mod.eval()

        for globally in (True, False):
            for percentage in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                for connections in (True, False):

                    pd = pruning_d.copy()
                    pd.matrix_data.globally = globally
                    pd.cut_data.percentage = percentage
                    pd.reshape_data.transposed = connections

                    new_mod = mod.prune(n_layers=[2, 3], pruning_data=pd)
                    res = new_mod.eval()
                    helper_model.save_res_prim(seed=s, f_and_b=connections, globally=globally, percentage=percentage, res_unpruned=res_unpruned, res_pruned=res, filename="data_LeNet/primitivity/density_weightarrangement.csv")





def run_scope(seeds:list):
    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")

    for s in seeds:
        mod = initialise_model(seed=s, model_id='100-300')
        mod.train()
        res_unpruned = mod.eval()

        for percentage in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            for globally in (True, False):
                pd = pruning_d.copy()
                pd.matrix_data.globally = globally
                pd.cut_data.percentage = percentage

                new_mod = mod.prune(n_layers=[2, 3], pruning_data=pd)
                res = new_mod.eval()

                helper_model.save_res_scope(seed=s, globally=globally,  percentage=percentage,  res_unpruned=res_unpruned, res_pruned=res, filename="data_LeNet/scope/density_scope.csv")





def run_schedule(seeds:list):
    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")

    for s in seeds:
        mod = initialise_model(seed=s, model_id='100-300')
        mod.train()
        res_unpruned = mod.eval()

        for percentage in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            for iterations in (1, 3, 5, 10):
                pd = pruning_d.copy()
                pd.iterations = iterations
                pd.cut_data.percentage = percentage

                new_mod = mod.prune(n_layers=[2, 3], pruning_data=pd)
                res = new_mod.eval()

                helper_model.save_res_schedule(seed=s, iterations=iterations,  percentage=percentage,  res_unpruned=res_unpruned, res_pruned=res, filename="data_LeNet/schedule/density_schedule.csv")






def run_percentage(seeds:list):

    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")

    for s in seeds:
        mod = initialise_model(seed=s, model_id='LeNet')
        mod.train()
        res_unpruned = mod.eval()
        for percentage in np.arange(0.05, 1.0, 0.05):
            pd = pruning_d.copy()
            pd.cut_data.percentage = percentage

            new_mod = mod.prune(n_layers=[2, 3], pruning_data=pd)
            res = new_mod.eval()
            helper_model.save_res_percentage(seed=s, percentage=percentage, res_unpruned=res_unpruned, res_pruned=res, filename="data_LeNet/pruning/percentage.csv")


def run_percentage_schedule(seeds:list):

    for s in seeds:
        mod = initialise_model(seed=s, model_id='LeNet')
        mod.train()
        res_unpruned = mod.eval()
        pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")
        for percentage in np.arange(0.05, 1.0, 0.05):
            for iterations in (1, 3, 5, 10):
                pd = pruning_d.copy()
                pd.cut_data.percentage = percentage
                pd.iterations = iterations

                new_mod = mod.prune(n_layers=[2, 3], pruning_data=pd)
                res = new_mod.eval()
                helper_model.save_res_schedule(seed=s, percentage=percentage, iterations=iterations, res_unpruned=res_unpruned, res_pruned=res, filename="data_LeNet/schedule/percentage_schedule.csv")


def run_percentage_scope(seeds:list):

    for s in seeds:
        mod = initialise_model(seed=s, model_id='LeNet')
        mod.train()
        res_unpruned = mod.eval()
        pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")
        for percentage in np.arange(0.05, 1.0, 0.05):
            for globally in (True, False):
                pd = pruning_d.copy()
                pd.cut_data.percentage = percentage
                pd.matrix_data.globally = globally

                new_mod = mod.prune(n_layers=[2, 3], pruning_data=pd)
                res = new_mod.eval()
                helper_model.save_res_scope(seed=s, globally=globally, percentage=percentage, res_unpruned=res_unpruned, res_pruned=res, filename="data_LeNet/scope/percentage_scope.csv")




def run_percentage_layers(seeds):

    for s in seeds:
        mod = initialise_model(seed=s, model_id='LeNet')
        mod.train()
        res_unpruned = mod.eval()
        pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")
        for percentage in np.arange(0.1, 1.0, 0.1):
            for layers in ([2], [3]):
                pd_f = pruning_d.copy()
                pd_f.cut_data.percentage = percentage
                pd_f.reshape_data.transposed = False

                new_mod_f = mod.prune(n_layers=layers, pruning_data=pd_f)
                res_f = new_mod_f.eval()
                helper_model.save_res_layers(seed=s, percentage=percentage, layers= layers, res_unpruned=res_unpruned, res_pruned=res_f, filename="data_LeNet/primitivity/sensitivity/300_100/layers_f.csv")

                pd_fb = pruning_d.copy()
                pd_fb.cut_data.percentage = percentage
                pd_fb.reshape_data.transposed = True

                new_mod_fb = mod.prune(n_layers=layers, pruning_data=pd_fb)
                res_fb = new_mod_fb.eval()
                helper_model.save_res_layers(seed=s, percentage=percentage, layers= layers, res_unpruned=res_unpruned, res_pruned=res_fb, filename="data_LeNet/primitivity/sensitivity/300_100/layers_fb.csv")




def save_scores_parameter(model:str, seed, parameter:str, range:list, folder:str):

    mod = initialise_model(seed=seed, model_id=model)
    mod.train()
    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")
    pruning_d.matrix_data.globally = True
    for i in range:

        pd = pruning_d.copy()
        setattr(pd.reshape_data, parameter, i)

        p_vecs = mod.calculate_vecs(n_layers=[2, 3], pruning_data=pd)

        dimensions = []
        dimensions.append(int(mod._W_trained[list(mod._W_trained.keys())[0]].shape[0]))
        for wl, w in mod._W_trained.items():
            dimensions.append(int(w.shape[1]))

        filename = ""
        for l in dimensions:
            filename += "_" + str(l)

        helper_model.save_p_vec(filename=f"{folder}/{model}_{mod._seed}_{filename}.h5", seed=float(i), p_vec=p_vecs)


def save_scores(model:str, seed, folder:str):

    mod = initialise_model(seed=seed, model_id=model)
    mod.train()
    pruning_d = pruning_data.load_pruning_data(filepath="pruning_config.json")
    pruning_d.matrix_data.globally = True

    p_vecs = mod.calculate_vecs(n_layers=[2, 3], pruning_data=pruning_d)

    dimensions = []
    dimensions.append(int(mod._W_trained[list(mod._W_trained.keys())[0]].shape[0]))
    for wl, w in mod._W_trained.items():
        dimensions.append(int(w.shape[1]))

    filename = ""
    for l in dimensions:
        filename += "_" + str(l)

    helper_model.save_p_vec(filename=f"{folder}/{model}_{mod._seed}_{filename}.h5", seed=1 , p_vec=p_vecs)








def create_datasets(seeds: list):
    run_most_least_random(seeds=seeds)
    save_scores_parameter(model="LeNet", seed=734161303, parameter="absolute", range=(True, False))
    run_positivity(seeds=seeds)
    save_scores_parameter(model="LeNet", seed=734161303, parameter="t", range=[0.001, 0.01, 0.1])
    save_scores_parameter(model="LeNet", seed=734161303, parameter="transposed", range=(True, False))
    run_weightarrangement(seeds=seeds)
    run_percentage_layers(seeds=seeds)


    run_scope(seeds=seeds)
    run_percentage_scope(seeds=seeds)
    run_schedule(seeds=seeds)
    run_percentage_schedule(seeds=seeds)


    run_percentage(seeds=seeds)


    save_scores(model="LeNet", seed=734161303, folder="data_monotonicity")
    save_scores(model="100-100-100-100", seed=734161303, folder="data_monotonicity")
    run_without_save(model="100-100-100-100", seed=734161303, layers=[2, 3, 4, 5])



def create_plots():
    density_tuning = helper_plots.acc_density_comparison(filename="data_LeNet/post_pruning/validity_finetune.csv",
                                                        hue="method",
                                                        labels ={1: "1", 2: "2", 3:"3"},
                                                        title = "Selection strategy",
                                                        legend=False,size=2.5,
                                                        clip=False,
                                                        legend_dist=1.2)
    # helper_plots.save_plot(plot=density_tuning, filename="plots_pdf/density_tuning.pdf")
    helper_plots.save_plot(plot=density_tuning, filename="plots_pgf/density_tuning.pgf")

    density_reset = helper_plots.acc_density_comparison(filename="data_LeNet/post_pruning/validity_reset.csv",
                                                        hue="method",
                                                        labels ={1: "1", 2: "2", 3:"3"},
                                                        title = "Selection strategy",
                                                        legend=False,size=2.5,
                                                        clip=False,
                                                        legend_dist=1.2)
    # helper_plots.save_plot(plot=density_reset, filename="plots_pdf/density_reset.pdf")
    helper_plots.save_plot(plot=density_reset, filename="plots_pgf/density_reset.pgf")


    density_random = helper_plots.acc_density_comparison(filename="data_LeNet/post_pruning/validity_random.csv",
                                                        hue="method",
                                                        labels ={1: "standard", 2: "inverse", 3:"random"},
                                                        title = "Selection strategy",
                                                        legend=True,size=2.5,
                                                        clip=False,
                                                        legend_dist=1.2)
    helper_plots.save_plot(plot=density_random, filename="plots_pdf/density_random.pdf")
    helper_plots.save_plot(plot=density_random, filename="plots_pgf/density_random.pgf")

    density_criterion = helper_plots.acc_density_comparison(filename="data_LeNet/criterion/validity_criterion.csv",
                                                        hue="method",
                                                        labels ={1: "standard", 2: "inverse", 3:"random"},
                                                        title = "Selection strategy",
                                                        legend=True,size=3.0,
                                                        clip=True,
                                                        legend_dist=0.85)
    # helper_plots.save_plot(plot=density_criterion, filename="plots_pdf/density_criterion.pdf")
    helper_plots.save_plot(plot=density_criterion, filename="plots_pgf/density_criterion.pgf")

    density_weightarrangement = helper_plots.acc_density_comparison(filename="data_LeNet/primitivity/density_weightarrangement.csv",
                                                        hue="f_and_b",
                                                        labels ={False: "asymmetric", True: "symmetric"},
                                                        title = "Weight arrangement",
                                                        legend=True,size=3.0,
                                                        clip=True,
                                                        legend_dist=0.85)
    # helper_plots.save_plot(plot=density_weightarrangement, filename="plots_pdf/density_weightarrangement.pdf")
    helper_plots.save_plot(plot=density_weightarrangement, filename="plots_pgf/density_weightarrangement.pgf")

    density_nonneg = helper_plots.acc_density_comparison(filename="data_LeNet/nonnegativity/density_nonneg.csv",
                                                        hue="magnitude",
                                                        labels ={False: "interval shift", True: "magnitude"},
                                                        title = "Nonnegativity adjustment",
                                                        legend=True,size=3.0,
                                                        clip=True,
                                                        legend_dist=0.85)
    # helper_plots.save_plot(plot=density_nonneg, filename="plots_pdf/density_nonneg.pdf")
    helper_plots.save_plot(plot=density_nonneg, filename="plots_pgf/density_nonneg.pgf")


    density_scope = helper_plots.acc_density_comparison(filename="data_LeNet/scope/density_scope.csv",
                                                        hue="globally",
                                                        labels ={False: "local", True: "global"},
                                                        title = "Scope",
                                                        legend=True,size=3.0,
                                                        clip=True,
                                                        legend_dist=0.85)
    # helper_plots.save_plot(plot=density_scope, filename="plots_pdf/density_scope.pdf")
    helper_plots.save_plot(plot=density_scope, filename="plots_pgf/density_scope.pgf")

    density_schedule = helper_plots.acc_density_comparison(filename="data_LeNet/schedule/density_schedule.csv",
                                                        hue="iterations",
                                                        labels ={1: "1", 3: "3", 5:"5", 10:"10"},
                                                        title = "Iterations",
                                                        legend=True,size=3.0,
                                                        clip=True,
                                                        legend_dist=0.85)
    # helper_plots.save_plot(plot=density_schedule, filename="plots_pdf/density_schedule.pdf")
    helper_plots.save_plot(plot=density_schedule, filename="plots_pgf/density_schedule.pgf")




    scores_nonneg_int = helper_plots.plot_p_vec(filename="data_LeNet/nonnegativity/scores/734161303__784_300_100_10.h5",
                                                sorting_row=0, 
                                                height=2,
                                                width=4,
                                                legend=True,
                                                hue_labels=("interval shift","magnitude"),
                                                title="Nonnegativity adjustment"
                                                )
    # helper_plots.save_plot(plot=scores_nonneg_int, filename="plots_pdf/scores_nonneg_int.pdf")
    helper_plots.save_plot(plot=scores_nonneg_int, filename="plots_pgf/scores_nonneg_int.pgf")

    scores_nonneg_mag = helper_plots.plot_p_vec(filename="data_LeNet/nonnegativity/scores/734161303__784_300_100_10.h5",
                                                sorting_row=1, 
                                                height=2,
                                                width=4,
                                                legend=False,
                                                hue_labels=("interval shift","magnitude"),
                                                title="Nonnegativity adjustment"
                                                )
    # helper_plots.save_plot(plot=scores_nonneg_mag, filename="plots_pdf/scores_nonneg_mag.pdf")
    helper_plots.save_plot(plot=scores_nonneg_mag, filename="plots_pgf/scores_nonneg_mag.pgf")


    scores_weightarrang_asym = helper_plots.plot_p_vec(filename="data_LeNet/primitivity/scores/734161303__784_300_100_10.h5",
                                                sorting_row=0, 
                                                height=2,
                                                width=4,
                                                legend=True,
                                                hue_labels=("asymmetric","symmetric"),
                                                title="Weight arrangement"
                                                )
    # helper_plots.save_plot(plot=scores_weightarrang_asym, filename="plots_pdf/scores_weightarrang_asym.pdf")
    helper_plots.save_plot(plot=scores_weightarrang_asym, filename="plots_pgf/scores_weightarrang_asym.pgf")

    scores_weightarrang_sym = helper_plots.plot_p_vec(filename="data_LeNet/primitivity/scores/734161303__784_300_100_10.h5",
                                                sorting_row=1, 
                                                height=2,
                                                width=4,
                                                legend=False,
                                                hue_labels=("asymmetric","symmetric"),
                                                title="Weight arrangement"
                                                )
    # helper_plots.save_plot(plot=scores_weightarrang_sym, filename="plots_pdf/scores_weightarrang_sym.pdf")
    helper_plots.save_plot(plot=scores_weightarrang_sym, filename="plots_pgf/scores_weightarrang_sym.pgf")


    scores_epsilon = helper_plots.plot_p_vec(filename="data_LeNet/primitivity/scores_epsilon/734161303__784_300_100_10.h5",
                                                sorting_row=0, 
                                                height=2,
                                                width=4,
                                                legend=True,
                                                hue_labels=("0.001","0.005","0.01", "0.01", "0.2", "0.5", "1.0"),
                                                title="Values for $\epsilon$"
                                                )
    # helper_plots.save_plot(plot=scores_epsilon, filename="plots_pdf/scores_epsilon.pdf")
    helper_plots.save_plot(plot=scores_epsilon, filename="plots_pgf/scores_epsilon.pgf")


    scores_monotonicity_fail = helper_plots.plot_p_vec(filename="data_monotonicity/100-100-100-100_734161303__784_100_100_100_100_10.h5",
                                                sorting_row=0, 
                                                height=2,
                                                width=4,
                                                legend=False,
                                                hue_labels=(),
                                                title=""
                                                )
    # helper_plots.save_plot(plot=scores_monotonicity_fail, filename="plots_pdf/scores_monotonicity_fail.pdf")
    helper_plots.save_plot(plot=scores_monotonicity_fail, filename="plots_pgf/scores_monotonicity_fail.pgf")

    scores_monotonicity_work = helper_plots.plot_p_vec(filename="data_monotonicity/LeNet_734161303__784_300_100_10.h5",
                                                sorting_row=0, 
                                                height=2,
                                                width=4,
                                                legend=False,
                                                hue_labels=(),
                                                title=""
                                                )
    # helper_plots.save_plot(plot=scores_monotonicity_work, filename="plots_pdf/scores_monotonicity_work.pdf")
    helper_plots.save_plot(plot=scores_monotonicity_work, filename="plots_pgf/scores_monotonicity_work.pgf")


    percentage_scope = helper_plots.acc_against_size(filename="data_LeNet/scope/percentage_scope.csv",
                                                    comparison=True,
                                                    hue="globally",
                                                    x="percentage",
                                                    x_label="Pruning ratio",
                                                    legend=True,
                                                    height=3.0,
                                                    width=3.0,
                                                    hue_labels={False: "local", True: "global"},
                                                    title="Scope")
    # helper_plots.save_plot(plot=percentage_scope, filename="plots_pdf/percentage_scope.pdf")
    helper_plots.save_plot(plot=percentage_scope, filename="plots_pgf/percentage_scope.pgf")

    percentage_schedule = helper_plots.acc_against_size(filename="data_LeNet/schedule/percentage_schedule.csv",
                                                    comparison=True,
                                                    hue="iterations",
                                                    x="percentage",
                                                    x_label="Pruning ratio",
                                                    legend=True,
                                                    height=3.0,
                                                    width=3.0,
                                                    hue_labels={1: "1", 3: "3", 5:"5", 10:"10"},
                                                    title="Iterations")
    # helper_plots.save_plot(plot=percentage_schedule, filename="plots_pdf/percentage_schedule.pdf")
    helper_plots.save_plot(plot=percentage_schedule, filename="plots_pgf/percentage_schedule.pgf")

    percentage_pruning = helper_plots.acc_against_size(filename="data_LeNet/pruning/percentage.csv",
                                                    comparison=False,
                                                    hue="",
                                                    x="size_rel_reduction",
                                                    x_label="Relative size reduction",
                                                    legend=False,
                                                    height=3.0,
                                                    width=3.0,
                                                    hue_labels={},
                                                    title="")
    # helper_plots.save_plot(plot=percentage_pruning, filename="plots_pdf/percentage_pruning.pdf")
    helper_plots.save_plot(plot=percentage_pruning, filename="plots_pgf/percentage_pruning.pgf")


    percentage_layer_LeNet_asym = helper_plots.acc_against_size(filename="data_LeNet/primitivity/sensitivity/300_100/layers_f.csv",
                                                    comparison=True,
                                                    hue="layers",
                                                    x="percentage",
                                                    x_label="Pruning ratio",
                                                    legend=False,
                                                    height=2.0,
                                                    width=2.0,
                                                    hue_labels={"[2]": "1", "[3]": "2"},
                                                    title="Hidden layer")
    # helper_plots.save_plot(plot=percentage_layer_LeNet_asym, filename="plots_pdf/percentage_layer_LeNet_asym.pdf")
    helper_plots.save_plot(plot=percentage_layer_LeNet_asym, filename="plots_pgf/percentage_layer_LeNet_asym.pgf")

    percentage_layer_LeNet_sym = helper_plots.acc_against_size(filename="data_LeNet/primitivity/sensitivity/300_100/layers_fb.csv",
                                                    comparison=True,
                                                    hue="layers",
                                                    x="percentage",
                                                    x_label="Pruning ratio",
                                                    legend=True,
                                                    height=2.0,
                                                    width=2.0,
                                                    hue_labels={"[2]": "1", "[3]": "2"},
                                                    title="Hidden layer")
    # helper_plots.save_plot(plot=percentage_layer_LeNet_sym, filename="plots_pdf/percentage_layer_LeNet_sym.pdf")
    helper_plots.save_plot(plot=percentage_layer_LeNet_sym, filename="plots_pgf/percentage_layer_LeNet_sym.pgf")


    percentage_layer_4100_asym = helper_plots.acc_against_size(filename="data_LeNet/primitivity/sensitivity/100_100_100_100/layers_f.csv",
                                                    comparison=True,
                                                    hue="layers",
                                                    x="percentage",
                                                    x_label="Pruning ratio",
                                                    legend=False,
                                                    height=2.0,
                                                    width=2.0,
                                                    hue_labels={"[2]": "1", "[3]": "2", "[4]": "3", "[5]": "4"},
                                                    title="Hidden layer")
    # helper_plots.save_plot(plot=percentage_layer_4100_asym, filename="plots_pdf/percentage_layer_4100_asym.pdf")
    helper_plots.save_plot(plot=percentage_layer_4100_asym, filename="plots_pgf/percentage_layer_4100_asym.pgf")

    percentage_layer_4100_sym = helper_plots.acc_against_size(filename="data_LeNet/primitivity/sensitivity/100_100_100_100/layers_fb.csv",
                                                    comparison=True,
                                                    hue="layers",
                                                    x="percentage",
                                                    x_label="Pruning ratio",
                                                    legend=True,
                                                    height=2.0,
                                                    width=2.0,
                                                    hue_labels={"[2]": "1", "[3]": "2", "[4]": "3", "[5]": "4"},
                                                    title="Hidden layer")
    # helper_plots.save_plot(plot=percentage_layer_4100_sym, filename="plots_pdf/percentage_layer_4100_sym.pdf")
    helper_plots.save_plot(plot=percentage_layer_4100_sym, filename="plots_pgf/percentage_layer_4100_sym.pgf")







create_datasets(seeds=seeds)
create_plots()