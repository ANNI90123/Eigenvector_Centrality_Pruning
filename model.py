import tensorflow as tf
import numpy as np

from pruning_data import PruningData 
import perronvec_calculator
import cut_calculator

class Model:

    def __init__(self, tfmodel: tf.keras.Sequential, seed: int, x_train, y_train, x_test, y_test):
        self._tfmodel = tfmodel

        self._seed = seed
        self._x_train = x_train
        self._y_train = y_train
        self._x_test = x_test
        self._y_test = y_test

        self._index_to_name = {i: layer.name for i, layer in enumerate(self._tfmodel.layers)}
        
        index_to_type = {i: str(type(layer)) for i, layer in enumerate(self._tfmodel.layers)}
        self._dense_layers_indices= []
        for i,t in index_to_type.items():
            if t == "<class 'keras.src.layers.core.dense.Dense'>":
                self._dense_layers_indices.append(i)


        self._W_trained = {}
        self._W_initialised = {}
        for i in self._dense_layers_indices:
            self._W_initialised[i] = self._get_weights(layer=i)

        

    def _get_weights(self, layer: int):
        layer = self._tfmodel.get_layer(index= layer)
        return layer.get_weights()[0]
    
    def _set_weight(self, layer: int, W_new: np.ndarray):
        l = self._tfmodel.get_layer(index=layer)
        l.set_weights([W_new ])

    def _set_weights(self, W_news:dict):
        for layer, weights in W_news.items():
            self._set_weight(layer=layer, W_new=weights)
    
    def get_number_weights(self):
        numb_weights=0
        for l,w in self._W_trained.items():
            numb_weights += w.shape[0]*w.shape[1]
        return numb_weights
    
    def _set_W_trained(self, W_trained:dict):
        self._W_trained = W_trained

    def _set_W_initialised(self, W_initialised: dict):
        self._W_initialised = W_initialised


    def cut_matrices(self, cuts:dict, W_original: dict):

        W_news = W_original.copy()
    
        for layer, cut in cuts.items():
            W_new_bf = W_news[layer-1].copy()
            W_new_af = W_news[layer].copy()
            if len(cut) != 0:
                # print(len(cut))
                for i in cut:
                    W_new_bf = np.block([[W_new_bf[:, 0:i], W_new_bf[:, i+1 :]]])
                    W_new_af = np.block([[W_new_af[0:i, :]], [W_new_af[i+1: , :]] ])
                    cut[:] = [x - 1 if x > i else x for x in cut]

                W_news[layer-1] = W_new_bf
                W_news[layer] = W_new_af

        return W_news
    
    
    

    def new_model_old_weights(self, cuts:dict, seed, initialisation: str, retraining: bool):

        if initialisation == "reset":
            W_original = self._W_initialised.copy()
        else:
            W_original = self._W_trained.copy()
        
        W_news = self.cut_matrices(cuts=cuts, W_original=W_original)


        new_config = self._tfmodel.get_config().copy()

        for layer, weights in W_news.items():
            if int(weights.shape[0]) == 0:
                print("New weights have to be initialised")
                return self.new_model_new_weights(W_news=W_news, seed=seed)
            else:
                for l in new_config["layers"]:
                    if l["config"]["name"] == self._index_to_name[layer]:
                        l["config"]["units"] = weights.shape[1]
                        l["build_config"]["input_shape"]=(None, weights.shape[0])
        

        new_tfmodel = tf.keras.Sequential.from_config(config= new_config)
        new_tfmodel.compile(optimizer='adam',
                            loss='categorical_crossentropy',
                            metrics=['accuracy', 'precision', 'recall', tf.keras.metrics.F1Score(average='macro',name='f1_score')])

        new_model = Model(tfmodel=new_tfmodel, seed=self._seed, x_train=self._x_train, y_train=self._y_train, x_test=self._x_test, y_test=self._y_test)
        

        if initialisation == "reset" or initialisation == "weights":
            new_model._set_weights(W_news=W_news)
            new_model._set_W_initialised(W_news)
            new_model._set_W_trained(W_news)
        

        if retraining:
            new_model.train()



        return new_model
    

    def new_model_new_weights(self, W_news: dict, seed: int):

        pops = []

        W_news_cut = {}
        W_news_cut_indexes = {}
        initializer = tf.keras.initializers.GlorotUniform(seed = seed)
        for layer, weights in W_news.items():
            if int(weights.shape[0]) == 0:
                W_news_cut.pop((layer-1))
                pops.append((layer-1))
                W_news_cut[layer] = initializer(shape=(int(W_news[layer-1].shape[0]), int(weights.shape[1]))) 
                W_news_cut_indexes[layer - int(len(pops))] = initializer(shape=(int(W_news[layer-1].shape[0]), int(weights.shape[1])))
            else:
                W_news_cut[layer] = W_news[layer]
                W_news_cut_indexes[layer - int(len(pops))] = W_news[layer]
            
        new_config = self._tfmodel.get_config().copy()

        for layer, weights in W_news_cut.items():
            for l in new_config["layers"]:
                if l["config"]["name"] == self._index_to_name[layer]:
                    l["config"]["units"] = weights.shape[1]
                    l["build_config"]["input_shape"]=(None, weights.shape[0])
        
        for layer in pops:
            for l in new_config["layers"]:
                if l["config"]["name"] == self._index_to_name[layer]:
                    new_config["layers"].remove(l)
        

        new_tfmodel = tf.keras.Sequential.from_config(config= new_config)
        new_tfmodel.compile(optimizer='adam',
                            loss='categorical_crossentropy',
                            metrics=['accuracy', 'precision', 'recall', tf.keras.metrics.F1Score(average='macro',name='f1_score')])
        

        new_model = Model(tfmodel=new_tfmodel, seed=self._seed, x_train=self._x_train, y_train=self._y_train, x_test=self._x_test, y_test=self._y_test)

        new_model._set_weights(W_news=W_news_cut_indexes)

        return new_model
    







    def prune(self, n_layers: list, pruning_data: PruningData):
        if pruning_data.iterations == 1:
            new_model = self.one_shot_pruning(n_layers=n_layers, pruning_data=pruning_data)
        else:
            adapted_pruning_data = pruning_data.copy()
            adapted_pruning_data.cut_data.percentage = 1 - ((1 - pruning_data.cut_data.percentage) ** (1/pruning_data.iterations))
            new_model = self.iterative_pruning(iterations=adapted_pruning_data.iterations, n_layers=n_layers, pruning_data=adapted_pruning_data)

        return new_model
    


    

    def one_shot_pruning(self, n_layers: list, pruning_data: PruningData):

        # based on the matrix data
        # collect the needed matrices
        # let those matrices be reshaped
        # let the perronvector of those matrices be calculated
        matrix_data = pruning_data.matrix_data

        p_vecs = {}

        if matrix_data.globally:
            p_vec = perronvec_calculator.p_vec_from_Ms(Ms=self._W_trained, reshape_data=pruning_data.reshape_data)
            
            pos = int(self._W_trained[list(self._W_trained.keys())[0]].shape[0])
            for wl, w in self._W_trained.items():
                nl = wl + 1
                p_vec_interest = p_vec[pos:pos + int(w.shape[1])]
                p_vecs[nl] = p_vec_interest
                pos += int(w.shape[1])

        else:
            for nl in  n_layers:
                p_vec_l = perronvec_calculator.p_vec_from_Ms(Ms={(nl-1): self._W_trained[nl-1]}, reshape_data=pruning_data.reshape_data)
                p_vec_interest_l = p_vec_l[int(self._W_trained[nl-1].shape[0]): len(p_vec_l)]

                p_vec_r = perronvec_calculator.p_vec_from_Ms(Ms={(nl): self._W_trained[nl]}, reshape_data=pruning_data.reshape_data)
                p_vec_interest_r = p_vec_r[0:int(self._W_trained[nl].shape[0])]

                if matrix_data.left_right_both == "l":
                    p_vecs[nl] = p_vec_interest_l
                elif matrix_data.left_right_both == "r":
                    p_vecs[nl] = p_vec_interest_r
                else: 
                    p_vecs[nl] = {"l": p_vec_interest_l, "r": p_vec_interest_r}

        
        # let the cut be indices of the nodes that should be pruned
        cuts = cut_calculator.cut_from_p_vecs(p_vecs= p_vecs, n_layers= n_layers, cut_data=pruning_data.cut_data)



        # cut the matrices
        # instatiate a new model with the cut matrices
        # return the new model
        new_model = self.new_model_old_weights(cuts=cuts, seed=self._seed, initialisation = pruning_data.initialisation, retraining= pruning_data.retraining)

        return new_model
    


    def iterative_pruning(self, iterations: int, n_layers: list, pruning_data: PruningData):

        model = self
        for i in range (iterations):
            model = model.one_shot_pruning(n_layers= n_layers, pruning_data=pruning_data)

        return model



    def calculate_vecs(self, n_layers: list, pruning_data: PruningData):

        matrix_data = pruning_data.matrix_data

        if matrix_data.globally:
            p_vec = perronvec_calculator.p_vec_from_Ms(Ms=self._W_trained, reshape_data=pruning_data.reshape_data)
            return p_vec
        else:
            p_vecs = {}
            for nl in  n_layers:
                p_vec_l = perronvec_calculator.p_vec_from_Ms(Ms={(nl-1): self._W_trained[nl-1]}, reshape_data=pruning_data.reshape_data)

                p_vec_r = perronvec_calculator.p_vec_from_Ms(Ms={(nl): self._W_trained[nl]}, reshape_data=pruning_data.reshape_data)

                p_vecs[nl] = {"l": p_vec_l, "r": p_vec_r}

            return p_vecs






    def train(self):
        self._tfmodel.fit(self._x_train, self._y_train, epochs=5)
        for i in self._dense_layers_indices:
            self._W_trained[i] = self._get_weights(layer=i)





    def eval(self):
        numb_weights = self.get_number_weights()
        res = self._tfmodel.evaluate(self._x_test, self._y_test)
        res.append(numb_weights)

        return res



