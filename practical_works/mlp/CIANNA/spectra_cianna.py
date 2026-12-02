#Example based on the CIANNA V-1.1.0.4 experimental version and API (see documentation on cianna.obspm.fr)

import numpy as np
import os, sys, glob

#uncomment and update path to use local install of CIANNA instead of global
#sys.path.insert(0,glob.glob('/path_to_cianna/build/')[-1])
import CIANNA as cnn


# Loading data and pre process

if(not os.path.isdir("stellar_spectra_data")):
	os.system("wget https://share.obspm.fr/s/ANxKkxAZoKmXzRw/download/stellar_spectra_data.tar.gz")
	os.system("tar -xzf stellar_spectra_data.tar.gz")

raw_data = np.loadtxt("stellar_spectra_data/train.dat")
raw_target = np.loadtxt("stellar_spectra_data/target.dat")

nb_dat = np.shape(raw_data)[0]
in_dim = np.shape(raw_data)[1]
out_dim = 7

input_data = raw_data[:,:in_dim] #Bias is added by CIANNA

input_data[:,:] -= np.mean(input_data[:,:], axis = 0)
input_data[:,:] /= np.max(np.abs(input_data[:,:]), axis = 0)

per_class_id_list = []
for i in range(0, out_dim):
	temp = np.where(np.argmax(raw_target[:,:], axis=1) == i)[0]
	per_class_id_list.append(temp)
	#print (" C%d : %d"%(i, len(temp)))

#Keep 300 with observed class proportions as valid/test set
keep_val_per_class = [3,36,29,52,81,88,11]

valid_data = []
valid_target = []
for i in range(0, out_dim):
	valid_data.append(input_data[per_class_id_list[i][-keep_val_per_class[i]:]])
	valid_target.append(raw_target[per_class_id_list[i][-keep_val_per_class[i]:]])

valid_data = np.asarray(np.concatenate(valid_data, axis=0), dtype="float32")
valid_target = np.asarray(np.concatenate(valid_target, axis=0), dtype="float32")
#End up with 300 validation spectra and their target class

item_per_iter = 768
# Training class rebalance
class_balance = [5,40,40,60,60,60,25]
class_balance = class_balance/np.sum(class_balance)

train_data = np.zeros((item_per_iter, in_dim), dtype="float32")
train_target = np.zeros((item_per_iter, out_dim), dtype="float32")

cnn.init(b_size=32, optimizer=cnn.adam(), comp_meth="C_CUDA")

# Create the static validation set
cnn.create_dataset("VALID", size=np.sum(keep_val_per_class) , input=valid_data, target=valid_target)

cnn.input(nb_features=in_dim)

#Arch 1
#cnn.dense(nb_neurons=8, activation="LOGI")
#cnn.dense(nb_neurons=out_dim, activation="SMAX")

#Arch 2
cnn.dense(nb_neurons=64, activation="RELU")
cnn.dense(nb_neurons=64, activation="RELU")
cnn.dense(nb_neurons=out_dim, activation="SMAX")

for l_iter in range(0,3000):
	
	#Draw a new training sample with rebalanced proportion at every iteration (some items will repeat in each iter)
	l_class = np.random.choice(out_dim, item_per_iter, p=class_balance)
	
	for i in range(0, item_per_iter):
		item_id = np.random.choice(per_class_id_list[l_class[i]][:-keep_val_per_class[l_class[i]]])
		train_data[i,:] = input_data[item_id,:]
		train_target[i,:] = raw_target[item_id,:]*0.95 + 0.05/out_dim #Add label smoothing
	
	cnn.create_dataset("TRAIN", size=item_per_iter, input=train_data, target=train_target, silent=1)

	cnn.train(nb_iter=1, learning_rate=0.0002, end_learning_rate=0.00001, weight_decay=0.005, decoupled_wdecay=1, 
		confmat=1, control_interv=100, save_every=0, silent=2)

	cnn.delete_dataset("TRAIN", silent=1)

cnn.perf_eval()














