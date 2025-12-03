# This script offers the structure of MLP(multi layer perceptron) model, which can be trained with deep-learning SGD method.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MLP(nn.Module):
    """
    One layer consists of what as below:
        - 1 Dense Layer
        - 1 Layer Norm
        - 1 ReLU (Activation) you can replace it with LeakyReLU or Tanh, Sigmoid 
    
    n= n_layer
    layer_1 :  (in: Batch X n_input,  out: Batch X n_intermediate_nodes)
    layer_2 ~ layer_n-1 : (in: Batch X n_intermediate_nodes,  out: Batch X n_intermediate_nodes)
    layer_n : (in: Batch X n_intermediate_nodes, out : Batch X n_output)
    """
    def __init__(self, n_layer, n_input, n_intermediate_nodes, n_output=1, config=None, relu=nn.ReLU, inplace=False):
        super().__init__()
        leaky_relu = nn.LeakyReLU(negative_slope=0.1, inplace = inplace)
        self.n_layer = n_layer
        self.config = config
        if n_layer >= 2 :    
            self.add_module( # layer1
            f"mlp_layer1",
            nn.Sequential(
                nn.Linear(n_input, n_intermediate_nodes),
                nn.LayerNorm(normalized_shape = n_intermediate_nodes),
                ),
            )
            
            if self.config.use_leaky_relu : 
                for i in range(2, n_layer): # add layer2 ~ layer_n-1 with Activation Function(LeakyReLU)
                    self.add_module(
                        f"mlp_layer{i}",
                        nn.Sequential(
                            nn.Linear(n_intermediate_nodes, n_intermediate_nodes),
                            nn.LayerNorm(normalized_shape=n_intermediate_nodes),
                            leaky_relu,
                    ),
                )
            else :
                for i in range(2, n_layer): # add layer2 ~ layer_n-1 w/o Activation Function
                    self.add_module(
                        f"mlp_layer{i}",
                        nn.Sequential(
                            nn.Linear(n_intermediate_nodes, n_intermediate_nodes),
                            nn.LayerNorm(normalized_shape=n_intermediate_nodes),
                    ),
                )    
                
            self.add_module( # final layer_n
                f"mlp_layer{n_layer}",
                nn.Sequential(
                    nn.Linear(n_intermediate_nodes, n_output),
                )
            )
        else: #n_layer =1. MLP is made up of Only one FC layer
            self.add_module(
            f"mlp_layer1",
            nn.Sequential(
                nn.Linear(n_input, n_output),
                ),
            )
    def forward(self, x):
        for i in range(1, self.n_layer + 1):
            x = self.__getattr__(f"mlp_layer{i}")(x)
        '''
        if self.config.final_layer_tanh :
            x = torch.tanh(x) #force the ACR_pred range into -1 ~ +1
            x = 200 * x + 200*torch.ones_like(x) # Convert ACR into 200*tanh(ACR)+200, to force the range of ACR_value into 0 ~ +400
        '''
        return x    
    def initialize_params(self):
        for param in self.parameters():
            if param.requires_grad:
                nn.init.uniform_(param, a=-3.0, b=3.0)

class Logistic_Model(nn.Module):
    """
    One layer consists of what as below:
        - n Dense Layer (n is determined by n_layer in config.yaml)
        - 1 Layer Norm per each dense layer
    There is one Softmax Layer as a final layer (to predict probabilities for A1,A2,A3 group. Sum of probs is 1)
    n= n_layer
    layer_1 :  input w/ [Batch. n_input]  output w/ [Batch , n_intermediate_nodes]
    layer_2~_n-1 : input w/ [Batch , n_nodes],  output w/ [Batch X n_intermediate_nodes]
    layer_n : input w/ [Batch, n_nodes], output w/ [Batch , n_output]
    """
    def __init__(self, n_layer, n_input, n_intermediate_nodes, n_output=3, config=None, relu=nn.ReLU, inplace=False):
        # n_output = vector_length of output of final layer
        # In MLP model, n_output=1 to predict 1-D scalar MACR value
        # In Logistic model, n_output =3 to predict probs for 3 classes(A1/A2/A3)
        super().__init__()
        leaky_relu = nn.LeakyReLU(negative_slope=0.1, inplace = inplace)

        self.inplace = inplace
        self.n_layer = n_layer
        self.config = config        
        if n_layer >= 2 :    
            self.add_module(
            f"mlp_layer1",
            nn.Sequential(
                nn.Linear(n_input, n_intermediate_nodes),
                nn.LayerNorm(normalized_shape = n_intermediate_nodes),
                ),
            ) # add layer1
            
            if self.config.use_leaky_relu :
                for i in range(2, n_layer): # add layer2 ~ layer_n-1 with Activation Function(LeakyReLU)
                    self.add_module(
                        f"mlp_layer{i}",
                        nn.Sequential(
                            nn.Linear(n_intermediate_nodes, n_intermediate_nodes),
                            nn.LayerNorm(normalized_shape=n_intermediate_nodes),
                            leaky_relu,
                    ),
                )
            else :
                for i in range(2, n_layer): # add layer2 ~ layer_n-1 w/o Activation Function
                    self.add_module(
                        f"mlp_layer{i}",
                        nn.Sequential(
                            nn.Linear(n_intermediate_nodes, n_intermediate_nodes),
                            nn.LayerNorm(normalized_shape=n_intermediate_nodes),
                    ),
                )
                    
            self.add_module( 
                f"mlp_layer{n_layer}",
                nn.Sequential(
                    nn.Linear(n_intermediate_nodes, n_output),
                )
            ) # add final layer_n
        else: #Case of n_layer =1. => MLP is made up of Single FC layer
            self.add_module(
            f"mlp_layer1",
            nn.Sequential(
                nn.Linear(n_input, n_output), #n_output = 3 = Activations before softmax for A1/A2/A3 group -> Different from n_output of Regression(= 1 = one continuous ACR)
                ),
            )
            
    def forward(self, x):
        for i in range(1, self.n_layer + 1):
            x = self.__getattr__(f"mlp_layer{i}")(x)
            x = F.softmax(x, dim=-1) #Apply Softmax to last dimension of activation x, converting x into 3 probablities
        return x # x is the tensor w/ size (Batch_n, 3). 3 columns represent probabilites of data to belong to group A1,A2,A3, (e.g. [0.7, 0.2, 0.1])
    
    def predict_discrete_label(self, x): # Get the Discrete Label(0:A1, 1:A2, 2:A3) from Pre-trained Logistic Model
        with torch.no_grad():
            prob_columns_for_A1A2A3_pred = self.forward(x)
            max_prob_label = torch.argmax(prob_columns_for_A1A2A3_pred, dim=1) # If j^th column has the biggest prob, confirm j as a discrete_index.
        return max_prob_label
    
    def initialize_params(self):
        for param in self.parameters():
            if param.requires_grad:
                nn.init.uniform_(param, a=-3.0, b=3.0) #initialzie weight and bias of MLP to belong to range of -3~3