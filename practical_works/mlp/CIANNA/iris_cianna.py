#Example based on the CIANNA V-1.1.0.4 experimental version and API (see documentation on cianna.obspm.fr)

import numpy as np
import sys, glob

#uncomment and update path to use local install of CIANNA instead of global
#sys.path.insert(0,glob.glob('/path_to_cianna/build/')[-1])
import CIANNA as cnn

nb_train = 100 # over 150


# Loading data and pre process

raw_data = np.loadtxt("../../data/iris.data")

nb_dat = np.shape(raw_data)[0]
in_dim = np.shape(raw_data)[1] - 1
out_dim = 3

input_data = raw_data[:,:in_dim] #Bias is added by CIANNA

targets = np.zeros((nb_dat,out_dim))
for i in range(0,nb_dat):
	targets[i,int(raw_data[i,in_dim])] = 1.0

# Normalize data

input_data[:,:] -= np.mean(input_data[:,:], axis = 0)
input_data[:,:] /= np.max(np.abs(input_data[:,:]), axis = 0)

# Split training and test dataset

input_test = input_data[nb_train:,:]
target_test = targets[nb_train:,:]

input_train = input_data[0:nb_train,:]
target_train = targets[0:nb_train,:]

# Initialize CIANNA and fill internal datasets

cnn.init(b_size=8, optimizer=cnn.sgd(momentum=0.9), comp_meth="C_BLAS") #Change comp_meth to C_CUDA to compute on GPU

cnn.create_dataset("TRAIN", size=nb_train    , input=input_train, target=target_train)
cnn.create_dataset("VALID", size=150-nb_train, input=input_test, target=target_test)
cnn.create_dataset("TEST" , size=150-nb_train, input=input_test, target=target_test)

# Create the network architecture

cnn.input(nb_features=in_dim)
cnn.dense(nb_neurons=8, activation="LOGI")
cnn.dense(nb_neurons=3, activation="SMAX")

# Train the architecture for nb_iter over the TRAIN dataset. Periodic check on the VALID dataset

cnn.train(nb_iter=1000, learning_rate=0.02, end_learning_rate=0.002, confmat=1, control_interv=100, save_every=0, silent=2)

# Provide information about the network computational performance
cnn.perf_eval()

# Now that the network is trained, perform a prediction over the TEST dataset

pred_result = cnn.forward(saving=0, no_error=1, return_output=1)

pred_class = np.argmax(pred_result, axis=1)
true_class = np.argmax(target_test, axis=1)

print ("Test set accuracy:", len(np.where(pred_class == true_class))/len(true_class))


