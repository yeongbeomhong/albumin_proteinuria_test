
import glob
import os
import os.path
import time
import random
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
# A1 means the normal human group whose albumin < 30
# A2 means the abnormal human group whose 300 >= albumin >= 30
# A3 means the severe dangerous group whose albumin > 300
# The aim of this research is developing AI who can diagnose the patient's albumin class(A1/A2/A3), especially on A2, to cure the patient before he becomes A3.


class Medical_Dataset(Dataset): # Dataset shared on Linear Model and Logistic Model
    def __init__(self, config = None, mode = "train"): #mode must be string, one of 'train' 'test' 'valid' 'whole' 'no_split'
        self.config = config
        self.mode = mode
        csv_path = f"./csv_raw_data/{config.dataset_choice}.csv" #{config.dataset_choice} = 1 or 2 or 3 or CDM
        csv = pd.read_csv(csv_path)
        csv = csv.drop(columns=csv.columns[0], axis=1) #Drop the contents of 1st column(patient ID) to avoid feeding them to DNN layers.
        csv_tensor = torch.tensor(csv.values, dtype=torch.float32) # You dont need to do csv.drop(rows=csv.rows) to elimnate the Titles of Variables. Just use "csv.values" to do that job.
        
        # Remove rows with at least one NaN (Remove rows that include empty_input_var or empty_ACR, to unify dimension of patient data)
        csv_tensor = csv_tensor[~torch.isnan(csv_tensor).any(dim=1)]
        ACR_column = csv_tensor[:, -1]
        
        row_indices_A1 = ACR_column < 30 # Pick all data whose ACR < 30 from source dataset
        row_indices_A2 = (ACR_column >= 30) & (ACR_column <= 300)
        row_indices_A3 = ACR_column > 300
        csv_tensor_A1 = csv_tensor[row_indices_A1]
        csv_tensor_A2 = csv_tensor[row_indices_A2]
        csv_tensor_A3 = csv_tensor[row_indices_A3]

        # Split each group of data into Train/Valid set.
        # Option 1 : Use the whole dataset
        # A1 : A2 : A3 ratio must be preserved in train set and valid set as same as whole datasset(sourse dataset.)
        # It the distribution ratio of A1 : A2 : A3 = 300 : 200: 100 -> Then train A1:A2:A3 = 240: 160 :80, valid A1:A2:A3 = 60 :40 :20
        train_num_A1 = round(csv_tensor_A1.shape[0] * config.train_split_portion/100)
        train_num_A2 = round(csv_tensor_A2.shape[0] * config.train_split_portion/100)
        train_num_A3 = round(csv_tensor_A3.shape[0] * config.train_split_portion/100)
        
        '''
        # Option 2: Try Small sub-dataset offering fast epochs, to check that whole code process(train + valid + wandb) is working properly.
        csv_tensor_A1 = csv_tensor_A1[0:32]
        csv_tensor_A2 = csv_tensor_A2[0:32]
        csv_tensor_A2 = csv_tensor_A2[0:32]
        train_num_A1 = 16
        train_num_A2 = 16
        train_num_A3 = 16
        '''
        
        if self.mode == "train" : 
            A1_train = csv_tensor_A1[:train_num_A1]
            A2_train = csv_tensor_A2[:train_num_A2]
            A3_train = csv_tensor_A3[:train_num_A3]
            self.input_and_ACR = torch.cat((A1_train, A2_train , A3_train), dim=0)
            self.discrete_label = torch.zeros(self.input_and_ACR.shape[0], dtype=torch.long) # A1 group : albumin <30
            self.discrete_label[train_num_A1 : train_num_A1+train_num_A2] = 1 # A2 group : 30<=albumin <=300
            self.discrete_label[train_num_A1+train_num_A2 : ] = 2 # A3 group : albumin > 300
        elif self.mode == "test" or self.mode == "valid" :
            A1_test = csv_tensor_A1[train_num_A1: ] # Gather remaining A1 data, excluding A1 data belong to train set
            A2_test = csv_tensor_A2[train_num_A2: ]
            A3_test = csv_tensor_A3[train_num_A3: ]
            self.input_and_ACR = torch.cat((A1_test, A2_test, A3_test), dim=0)
            self.discrete_label = torch.zeros(self.input_and_ACR.shape[0], dtype=torch.long)  # A1 group : albumin <30
            self.discrete_label[A1_test.shape[0] : A1_test.shape[0] + A2_test.shape[0]] = 1  # A2 group : 30<=albumin <=300
            self.discrete_label[A1_test.shape[0] + A2_test.shape[0] : ] = 2  # A3 group : albumin > 300
        elif self.mode == "whole" or self.mode == "no_split" :
            self.input_and_ACR = torch.cat((csv_tensor_A1, csv_tensor_A2, csv_tensor_A3), dim=0)
            num_A1 = csv_tensor_A1.shape[0]
            num_A2 = csv_tensor_A2.shape[0]
            num_A3 = csv_tensor_A3.shape[0]
            self.discrete_label = torch.zeros(self.input_and_ACR.shape[0], dtype=torch.long)
            self.discrete_label[num_A1 : num_A1 + num_A2] = 1
            self.discrete_label[num_A1 + num_A2 : ] =2
        else:
            raise ValueError("The mode of dataset must be one of 'train' 'test' 'valid' 'whole' 'no_split'. Plz refine the config.yaml")
        if not self.input_and_ACR.shape[0] == len(self.discrete_label):
            raise ValueError("The num of [in_variables, continuous ACR] are different with the num of [discrete-ACR-label]")
        
    def data_num(self):
        A1_count = (self.discrete_label == 0).sum().item() # Volume of A1 group in Dataset
        A2_count = (self.discrete_label == 1).sum().item() # Volume of A2 group in Dataset
        A3_count = (self.discrete_label == 2).sum().item() # Volume of A3 group in Dataset
        print(f"Number of data of each group => A1 : {A1_count}, A2 : {A2_count}, A3 : {A3_count}")
        return {"A1_num" : A1_count, "A2_num" : A2_count, "A3_num" : A3_count}
    
    def __len__(self):
        return self.input_and_ACR.shape[0]
        
    def __getitem__(self, idx):
        variables = self.input_and_ACR[idx, :-1] # Input variables of idx'th human data (= age/sex/blood/urine info)
        acr = self.input_and_ACR[idx, -1]  # Continuous value of ACR of idx'th human data (= Target of regression)
        discrete_label_GT = self.discrete_label[idx] # Discrete label of ACR of idx'th human data (= Target of Classification)
        return {"variables" : variables , "acr" : acr, "discrete_label_GT" : discrete_label_GT}


if __name__ == "__main__":
    import omegaconf
    def read_yaml_with_dot_parse(yaml_file): # Load and parse the YAML file
        config = omegaconf.OmegaConf.load(yaml_file)
        return config
    config = read_yaml_with_dot_parse("./linear_config.yaml")
    example_train = Medical_Dataset(config = config, mode= "train") 
    # For CDM dataset and Train split 80% => len(example_train) = 112993 = A1_num + A2_num + A3_num = 62789 + 31706 + 18498
    example_test = Medical_Dataset(config = config, mode= "test")
    # For CDM dataset and Valid split 20% => len(example_test) = 28249 = A1_num + A2_num + A3_num = 15697 + 7927 + 4625
    # After excluding partial-empty data(Whose input or ACR is not-known), Total num of CDM data = 141242 =  112993 + 28249
    
    import pdb
    pdb.set_trace()