import torch
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt
import itertools
import numpy as np
import omegaconf
import random
import sys, os, glob
import argparse
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../")
from dataset_custom import Medical_Dataset
from model_structure import MLP
from sklearn.metrics import confusion_matrix , precision_score, recall_score, f1_score
from torch.utils.data.dataloader import DataLoader
import torch.optim as optim
import time

'''
[Albumin Prediction Model (Author : Woojin Ahn, Yeong-beom Hong)]
This Python file trains the Albumin_MLP model to predict Continuous_ACR values from input variables [age, sex, blood, and urine info] 
The training process employs regression task using MSE loss, 
but evaluation is done as classification: A1 (ACR < 30), A2 (30 ≤ ACR ≤ 300), and A3 (ACR > 300). 
This ensures more reliable metrics, as regression depends on ACR scaling. 
During validation/testing, outputs are converted to indices (0 for A1, 1 for A2, 2 for A3) using a softmax method in the MLP class.
'''

## STEP1. Load the config and linux terminal arguments ##
# config : It decides the Layer depth, Num of nodes of each layer, Length of input data, and Activation function
# Terminal arguments : It deecides the gpu selection 
# Enter this command in terminal : python train_test.py --gpu "0",  to choose the first GPU in your hardware.
# If no command is fed, CPU will be used during training.

def read_yaml_with_dot_parse(yaml_file): # Load and Parse the Config in yaml format.
    config = omegaconf.OmegaConf.load(yaml_file)
    return config

config = read_yaml_with_dot_parse("./linear_config.yaml")
random.seed(config.seed) #random seed is used to shuffle data, and to initialize the parameters of the model
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", default=None, help= "Select the GPU(e.g. command : python train_test.py --gpu '3')")
args = parser.parse_args()

if args.gpu is not None:
    os.environ.update({"CUDA_VISIBLE_DEVICES": str(args.gpu)})
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"  # Arrange indices of GPU devices to start from 0
    print(f"GPU {str(args.gpu)} will be used during training.")
    print('Count of using GPUs:', torch.cuda.device_count())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Choice of CPU/GPU  :{device}") #Check whether the device being used is GPU or CPU.
else:
    print("No specific GPU was chosen.")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Choice of CPU/GPU :{device}")  #Check whether the device being used is GPU or CPU.

import wandb # login wandb and set project name of loss graph
experiment_name = f"Linear_{config.loss_function}Loss_weight{config.weight_amp_A2_recall}_TrainSplit{config.train_split_portion}_lr{config.lr_start}_Batch{config.batch_size}" + \
    f"nlayer{config.n_layer}_node{config.n_intermediate_nodes}_LeakyReLU{config.use_leaky_relu}"
wandb.init(project= f"Albumin_MLP_Dataset-{config.dataset_choice}", name= experiment_name)

## STEP2. load the train dataset and test dataset (import dataset class from dataset_custom.py)##
train_dataset = Medical_Dataset(config = config, mode = "train")
test_dataset = Medical_Dataset(config = config, mode = "test") 
# Firstly, Use the 20% of CDM dataset as a test set.
# Then, Test the trained model(=ckp) with other external dataset(KNHANES).

train_dataloader = DataLoader(
    train_dataset,
    batch_size=config.batch_size,
    shuffle=True,
    num_workers=config.num_workers, #num of cpu worker used for batch processing. default = 0
    pin_memory=False,
)
test_dataloader = DataLoader( 
    test_dataset,
    batch_size = config.batch_size,
    shuffle=False,
    num_workers=config.num_workers,
    pin_memory=False,
)


## STEP3. load the MLP regression model ##
sample_input = train_dataset[0]["variables"]
n_input = len(sample_input) # num of Input Variables per human_patient data
net = MLP(n_layer= config.n_layer, n_input = n_input , n_intermediate_nodes=config.n_intermediate_nodes, n_output =1, config=config)
# Final output of net = MACR_continuous_pred = 1-D scalar

# If load_checkpoint is True, load the trained parameters(weights and biases), assign those parameters to empty structure
if config.load_checkpoint :
    print("Continue training the pre-trained model from checkpoint.")
    print(f"Path of checkpoint is {config.checkpoint_path}")
    pretrained_state_dict = torch.load(config.checkpoint_path, map_location='cpu')
    net.load_state_dict(pretrained_state_dict["model_state_dict"])
    start_epoch = pretrained_state_dict["epoch"] # succeeding the last epoch of pre-trained ckp.
    print("The parameters has been loaded.")
else:
    print("The New Model will be trained from scratch_state.(with Randomly Initialized Parameters)")
    net.initialize_params() #initialzie_params() is method of Medical_Dataset Class.
    start_epoch = 0
net.to(device) # Send the net to GPU, to Accerlate Training

## GET Num of parameters ##
def print_num_param(net):
    for name, param in net.named_parameters():
        if param.requires_grad:
            print(f"Trainable Layer: {name}, Parameters: {param.numel()}")
        else:
            print(f"Non-Trainable Layer: {name}, Parameters: {param.numel()}")
    return None
print_num_param(net)
trainable_parameters_list = filter(lambda p: p.requires_grad, net.parameters())
num_trainable_parameters = sum([torch.numel(p) for p in trainable_parameters_list])
print("\n Total num of trainable parameters : ", num_trainable_parameters )
    
## STEP4. Set the loss function,  optimizer  and  learning schedule ##
if config.loss_function == "MSE":
    if config.weight_amp_A2_recall is not None :
        def loss_function(pred_acr, GT_acr):
            weights = torch.ones_like(GT_acr)
            weights[(GT_acr >= 30) & (GT_acr <= 300)] = config.weight_amp_A2_recall  # Emphasize A2 class -> Penalize the error during predicting A2 Strongly
            loss = torch.mean(weights * (pred_acr - GT_acr) ** 2)
            return loss
    else :
        loss_function = nn.MSELoss(size_average=None, reduce=None, reduction="mean")
else:
    pass #TODO : If u wanna use other loss functions, add here.

optimizer = optim.SGD(filter(lambda x: x.requires_grad, net.parameters()), lr=config.lr_start)
# optimizer conducts the backprop of loss, only for Differentiable parameters (= requires_grad)
scheduler = optim.lr_scheduler.MultiStepLR(
    optimizer,
    [(x + 1) * config.lr_decay_period for x in range(100)], # epoch milestone to decrease lr : [decay_period, 2*decay_pereiod, ...., 100*decay_period]
    gamma=config.lr_decay_rate, #gamma = Decreasing rate(Multiplying factor) at each milestone
)


## STEP5. Train the model : Feed data into the net, Acquire the ACR_pred, and Calculate the MSELoss between ACR_pred and ACR_GT ##
# Main Train Loop (Zero_grad, Forward Propagation with net, Backprop, Save ckp parameters at each Test_period) #
time_start_train = time.time()
for epoch in tqdm(range(config.max_epoch), desc="epochs"):
    epoch += 1
    time_start_epoch = time.time()
    loss_total = 0
    avg_loss = 0
    batches_in_one_epoch = len(train_dataloader)
    print(f"There are {batches_in_one_epoch} batches per epoch, and {config.batch_size} human data per batch.")
    print(f"Start the training of {start_epoch + epoch}th epoch.")
    for batch_idx, batch in tqdm(enumerate(train_dataloader), desc="Batches") : # Iterations-Loop in one epoch
        
        batch["variables"] = batch["variables"].to(device) #Send Input variables into GPU
        batch["acr"] = batch["acr"].to(device) #Send Ground Truth ACR into GPU
        
        acr_pred = net(batch["variables"])
        loss_in_this_iteration = loss_function(acr_pred, batch["acr"].unsqueeze(1)) 
        #acr_pred has shape (Batch, 1) , batch["acr"](GT) has shape (Batch), So unify the shape into (Batch,1) by unsqueeze.
        
        optimizer.zero_grad() # Clear the grad values of previous iteration
        loss_in_this_iteration.backward() # Calculate the grad for each weight, bias of the model by backpropagation
        nn.utils.clip_grad_norm_(net.parameters(), config.grad_clip_thres)
        
        optimizer.step()  # Update model parameters with SGD formula : param_new = param_old - lr*grad
        loss_total +=  loss_in_this_iteration.detach().item() # Stack the loss into loss_total, to evaluate average loss of all iterations in one epoch
    scheduler.step() # Update the learning rate by epoch
    print("pred :", acr_pred)
    print("GT :", batch["acr"])
    print("loss_vector :", loss_in_this_iteration)
            
    avg_loss = loss_total / len(train_dataloader)
    print(f"Average loss of {start_epoch+epoch}th train epoch is : ", avg_loss)
    wandb.log({f"(train) Average {config.loss_function} loss of epoch": avg_loss,
               "epoch" : start_epoch+epoch,
               "Cumulative_time_all_epochs" : time.time() - time_start_train,
               "num_trainable_params" : num_trainable_parameters})
    print(f"Time Consumed for One Train Epoch is : ", time.time()-time_start_epoch)
    ## STEP6. Periodically test the model with torch.no_grad ##
    # Test the model with dataset which unseen during traing #
    # Measure the test performance with MSE loss, Classification metric(precision,recall,f1,NPV
    # Then draw the Confusion Matrix
    if (epoch % config.test_period == 0) and (epoch >= config.test_start) :
        test_loss_total = 0
        test_avg_loss = 0
        continuous_acr_pred_collect = torch.tensor([]).to(device)
        continuous_acr_GT_collect = torch.tensor([]).to(device)
        time_start_test_epoch = time.time()
        with torch.no_grad():
            for batch_idx, batch in tqdm(enumerate(test_dataloader), desc="Batches") : #Make sure you are using "test_dataloader", instead of "train_dataloader"
                # Batch-wise feeding of data into net isnt logically necessary, cuz we do not conduct SGD during test. 
                # However, we still split dataset into batches since feeding whole dataset into GPU would exceed the memory size of GPU.
                batch["variables"] = batch["variables"].to(device) #Send Input variables into GPU
                batch["acr"] = batch["acr"].to(device) #Send Ground Truth MACR into GPU
                
                acr_pred = net(batch["variables"])
                loss_in_this_iteration = loss_function(acr_pred, batch["acr"].unsqueeze(1))
                test_loss_total += loss_in_this_iteration.detach().item() # Stack the loss into loss_total, to evaluate average loss throughout all iterations in one epoch
                continuous_acr_pred_collect = torch.cat((continuous_acr_pred_collect, acr_pred.detach().squeeze()), dim=0) # squeeze = flatten = remove the bracket between each acr
                continuous_acr_GT_collect = torch.cat((continuous_acr_GT_collect, batch["acr"].detach().squeeze()), dim=0)
        test_avg_loss = test_loss_total / len(test_dataloader) # (Sum of loss throughout N batchs) / (N)       
        discrete_label_pred_collect = torch.where(continuous_acr_pred_collect < 30, torch.tensor(0),  # Convert acr less than 30 into label 0
                                    torch.where(continuous_acr_pred_collect <= 300, torch.tensor(1),  # Convert 30<=acr<= 300 into label 1
                                    torch.tensor(2)))  # Remained acr is acr > 300 -> convert into label 2
        discrete_label_GT_collect = torch.where(continuous_acr_GT_collect < 30, torch.tensor(0),
                                    torch.where(continuous_acr_GT_collect <= 300, torch.tensor(1), 
                                    torch.tensor(2)))
        discrete_label_pred_collect = discrete_label_pred_collect.cpu().numpy()
        discrete_label_GT_collect = discrete_label_GT_collect.cpu().numpy()
        
        # Make confusion matrix
        cm = confusion_matrix(discrete_label_GT_collect, discrete_label_pred_collect)
        discrete_axis_name  = ["A1(ACR<30)", "A2(30<=ACR<=300)", "A3(300<ACR)"]
        
        # Plot and Save confusion matrix
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title(f'Confusion matrix during Test (epoch:{start_epoch+epoch})')
        plt.colorbar()
        tick_marks = np.arange(len(cm))
        plt.xticks(tick_marks, discrete_axis_name , rotation=45)
        plt.yticks(tick_marks, discrete_axis_name )
        fmt = 'd'
        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(j, i, format(cm[i, j], fmt),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
        plt.ylabel('GT label')
        plt.xlabel('Pred label')
        plt.tight_layout()
        plt.show()
        matrix_save_path = config.confusion_matrix_path + experiment_name + f"/test_cm_epoch{start_epoch+epoch}.png"
        if not os.path.exists(config.confusion_matrix_path + experiment_name):
            os.makedirs(config.confusion_matrix_path + experiment_name)
        else:
            pass
        plt.savefig(matrix_save_path)
        print(f"(epoch{start_epoch+epoch}) test confusion matrix is succesfully saved")
        
        # Save the ACR_continuous predicted by model for each patient in test dataset
        acr_pred_save_path = config.ACR_predict_example_path + experiment_name + f"/test_pred_epoch{start_epoch+epoch}.txt"
        if not os.path.exists(config.ACR_predict_example_path+ experiment_name):
            os.makedirs(config.ACR_predict_example_path + experiment_name)
        else:
            pass
        np.savetxt(acr_pred_save_path, continuous_acr_pred_collect.cpu().numpy())
        acr_GT_save_path = config.ACR_predict_example_path + experiment_name + f"/test_GT_epoch{start_epoch+epoch}.txt"
        np.savetxt(acr_GT_save_path, continuous_acr_GT_collect.cpu().numpy())
        print(f"(epoch{start_epoch+epoch}) test acr values are succesfully saved")
        
        ## Calculate the Precision(=PPV), Recall(=Sensitivity), F1 score, NPV ##
        # Argument Order in scikit_precision, recall, f1 => GT former, Pred latter
        precision = precision_score(discrete_label_GT_collect, discrete_label_pred_collect, average=None) # Precision = PPV
        recall = recall_score(discrete_label_GT_collect, discrete_label_pred_collect, average=None) # Recall = sensitivity
        f1 = f1_score(discrete_label_GT_collect, discrete_label_pred_collect, average=None)
        
        A1_TN = np.sum(cm[1:, 1:]) # NPV
        A1_FN = np.sum(cm[0, 1:])
        A1_NPV = A1_TN / (A1_TN + A1_FN )
        A2_TN = np.sum(np.delete(np.delete(cm, 1, axis=0), 1, axis=1))
        A2_FN = cm[1, 0] + cm[1, 2]
        A2_NPV = A2_TN  / (A2_TN + A2_FN)
        A3_TN = np.sum(cm[:2, :2])
        A3_FN = np.sum(cm[2, :2])
        A3_NPV = A3_TN  / (A3_TN + A3_FN)
        
        wandb.log({f"(Validation) Average {config.loss_function}_loss of Regression in one epoch": test_avg_loss,
               "epoch" : start_epoch+epoch, #Count of epochs are shared between train and valid porcess
               "A1_precision(PPV)" : precision[0],
               "A1_recall(sensitivity)" : recall[0],
               "A1_F1_score" : f1[0],
               "A1_NPV" : A1_NPV,
               "A2_precision(PPV)" : precision[1],
               "A2_recall(sensitivity)" : recall[1],
               "A2_F1_score" : f1[1],
               "A2_NPV" : A2_NPV,
               "A3_precision(PPV)" : precision[2],
               "A3_recall(sensitivity)" : recall[2],
               "A3_F1_score" : f1[2],
               "A3_NPV" : A3_NPV}
            )
        print(f"{start_epoch+epoch}th Epoch : Validation Precision, Recall, F1, NPV are saved in wandb website")
        
        # Save the trained parameters in checkpoint folder
        if not os.path.exists(config.checkpoint_path + experiment_name):
            os.makedirs(config.checkpoint_path  + experiment_name)
        ckp_path = config.checkpoint_path + experiment_name + f"/epoch{start_epoch + epoch}.pt"
        torch.save({
            'epoch': start_epoch + epoch,
            'model_state_dict': net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
            }, ckp_path)
        print(f"{start_epoch+epoch}th Epoch : The trained parameters are saved at {ckp_path}")
        print(f"{start_epoch+epoch}th Epoch : Time Consumed for One Validation Epoch is : ", time.time()-time_start_test_epoch)

## Train and Validation has finished. ##