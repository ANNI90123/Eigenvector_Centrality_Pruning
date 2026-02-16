from dataclasses import dataclass
import json

@dataclass
class MatrixData:
    left_right_both: str 
    globally: bool = False
    

@dataclass
class ReshapeData:

    absolute: bool = True
    transposed: bool = True
    t: float = 0.001


@dataclass
class CutData:

    percentage: float = 0.1
    method: int = 0
    monotony: bool = False


    

@dataclass
class PruningData:
    matrix_data: MatrixData
    reshape_data: ReshapeData
    cut_data: CutData
    iterations: int = 3
    initialisation: str = "reset" # either "random" for random reinitialisation, "reset" for a reset to the original initialisation, "weights" for keeping the trained weights
    retraining: bool = False


    def copy(self):
        md = MatrixData(left_right_both=self.matrix_data.left_right_both, 
                        globally=self.matrix_data.globally)
        rd = ReshapeData(absolute=self.reshape_data.absolute, 
                         transposed=self.reshape_data.transposed,
                         t=self.reshape_data.t)
        cd = CutData(percentage=self.cut_data.percentage,
                     method=self.cut_data.method, 
                     monotony=self.cut_data.monotony )
        pd = PruningData(matrix_data=md, reshape_data=rd, cut_data=cd, iterations=self.iterations, initialisation=self.initialisation, retraining=self.retraining)

        return pd


    
def load_pruning_data(filepath: str):
    with open(filepath) as json_file:
        data = json.load(json_file)

        matrix_data = MatrixData(left_right_both=data["matrix_data"]["left_right_both"],
                                 globally=data["matrix_data"]["globally"])
        reshape_data = ReshapeData(absolute=data["reshape_data"]["absolute"],
                                   transposed=data["reshape_data"]["transposed"],
                                   t=data["reshape_data"]["t"])
        cut_data = CutData(percentage=data["cut_data"]["percentage"], 
                           method=data["cut_data"]["method"],
                           monotony=data["cut_data"]["monotony"])
        iterations = data["iterations"]
        initialisation = data["initialisation"]
        retraining = data["retraining"]
        
        pruning_data = PruningData(matrix_data=matrix_data, reshape_data=reshape_data, cut_data=cut_data, iterations=iterations, initialisation=initialisation, retraining=retraining)

        return pruning_data

