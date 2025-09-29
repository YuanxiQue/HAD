import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nibabel as nib
import torch
from torch.utils.data import Dataset
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np
import math
import torch.nn.functional as F
import random
import time
from utils.bio_scale_reader import Excel_data_reader
from utils.read_from_excel import Excel_data_reader
from utils.five_cross_fold import generate_5_fold_indices
# ===================================================================================================

""" Dataset Class """

class Medical_Image_and_Table_Dataset(Dataset):

    def __init__(self,indics,all_info,pth_dir=None,inc_ind_mat=None,imgfill="zero",tabfill="zero"):
        """
        Initializes the data loader by scanning the specified directory for PET and MRI T1 image files 
        and loading the associated tabular data.
        Args:
            indics (list): List of data indices to be used.
            all_info (tuple): A tuple containing labels, MRI paths, PET paths, biomarkers, and scale information.
                - all_info[0]: Labels (list of integers).
                - all_info[1]: MRI data paths (list of strings).
                - all_info[2]: PET data paths (list of strings).
                - all_info[3]: Biomarker data (list).
                - all_info[4]: Scale data (list).
            pth_dir (str, optional): Directory path containing the image files. Defaults to None.
            inc_ind_mat (numpy.ndarray, optional): Mask matrix for missing data. Defaults to None.
            imgfill (str, optional): Method for filling missing image data. Options are "zero" or "mean". Defaults to "zero".
            tabfill (str, optional): Method for filling missing tabular data. Options are "zero". Defaults to "zero".
        Attributes:
            pth_dir (str): Directory path containing the image files.
            labels (numpy.ndarray): Array of labels for the data.
            mri_data_path (list): List of MRI data file paths.
            pet_data_path (list): List of PET data file paths.
            biomarker_list (list): List of biomarker data.
            scale_list (list): List of scale data.
            total_samples (int): Total number of samples in the dataset.
            indices (list): List of indices for the current subset of data.
            inc_ind_mat (numpy.ndarray): Mask matrix for missing data.
            pet_mean (numpy.ndarray or None): Mean PET data, if imgfill is set to "mean".
            imgfill (str): Method for filling missing image data.
            tabfill (str): Method for filling missing tabular data.
            current_path (list): List of tuples containing MRI and PET file paths for the current subset.
            current_labels (list): List of labels for the current subset.
            inc_bio_mat (list): Mask matrix for missing biomarker data.
            inc_scabit_mat (numpy.ndarray): Mask matrix for missing scale data.
        """
        self.pth_dir = pth_dir
        assert self.pth_dir is not None
        self.labels,self.mri_data_path, self.pet_data_path =  all_info[0],all_info[1],all_info[2]
        self.biomarker_list,self.scale_list = all_info[3],all_info[4]
        self.labels = np.array(self.labels,dtype=np.int64)

        self.total_samples = len(self.mri_data_path)
        
        self.indices = indics
        self.inc_ind_mat = inc_ind_mat
        self.pet_mean = None
        self.imgfill = imgfill
        self.tabfill = tabfill
        current_mri_path = [self.mri_data_path[idx] for idx in self.indices]
        current_pet_path = [self.pet_data_path[idx] for idx in self.indices]
        current_labels = [self.labels[idx] for idx in self.indices]
        self.current_path = list(zip(current_mri_path,current_pet_path))
        self.current_labels = current_labels
        
        if self.imgfill =="mean":
            assert inc_ind_mat is not None
            if pth_dir is not None:
                self.pet_mean = self.calculate_pet_mean(current_pet_path,self.inc_ind_mat,self.pth_dir)
            else: raise ValueError("pth_dir is None")
        all_biomarker_list, all_scale_list, all_inc_bio_mat,all_inc_sca_mat,all_inc_scabit_mat = _read_bio_and_scale(self.biomarker_list,self.scale_list)
        self.biomarker_list = [all_biomarker_list[idx] for idx in self.indices]
        self.scale_list = [all_scale_list[idx] for idx in self.indices]
        self.inc_bio_mat = [all_inc_bio_mat[idx] for idx in self.indices]
        self.inc_scabit_mat = np.array([all_inc_scabit_mat[idx] for idx in self.indices])
        self.inc_ind_mat = np.concatenate([self.inc_ind_mat,np.expand_dims(self.inc_bio_mat,1)],axis=-1)

    def __len__(self):
        return len(self.current_path)

    def __getitem__(self, idx):
        mri_path, pet_path = self.current_path[idx]
        if self.inc_ind_mat is not None:
            inc_ind_mat = self.inc_ind_mat[idx]
        else:inc_ind_mat =None
        mri_path = os.path.join(self.pth_dir,os.path.basename(mri_path).replace(".nii.gz",".pth"))
        pet_path = os.path.join(self.pth_dir,os.path.basename(pet_path).replace(".nii.gz",".pth"))
        mri_image = torch.load(mri_path,weights_only=True)
        pet_image = torch.load(pet_path,weights_only=True)
        if self.imgfill == "mean" and inc_ind_mat[1]==0:
            if self.pet_mean is not None:
                pet_image = self.pet_mean

        #=======================================================================================
        elif self.imgfill == "zero" and inc_ind_mat[0]==0:
            mri_image = torch.zeros_like(mri_image)
        elif self.imgfill == "zero" and inc_ind_mat[1]==0:
            pet_image = torch.zeros_like(pet_image)
        #=======================================================================================
        bio = self.biomarker_list[idx]
        scale = self.scale_list[idx]
        #=======================================================================================
        if self.tabfill == "zero":
            bio = torch.tensor(self.biomarker_list[idx], dtype=torch.float32)
            scale = torch.tensor(self.scale_list[idx], dtype=torch.float32)
            # fill 0
            if inc_ind_mat[3] == 0:
                bio = torch.zeros_like(bio.clone().detach())
            # fill 0
            if inc_ind_mat[2] == 0:
                scale = torch.zeros_like(scale.clone().detach())
        #=======================================================================================

        inc_scabit = self.inc_scabit_mat[idx]
        label = self.current_labels[idx]
        if inc_ind_mat is None:
            inc_ind_mat = torch.ones([4])
        return torch.stack((mri_image, pet_image),dim=0),scale,bio,\
            label,(mri_path,pet_path),torch.tensor(inc_ind_mat),torch.tensor(inc_scabit)
        

    def load_and_transform_image(self, file_path):
        image = nib.load(file_path)
        data = image.get_fdata()
        data=np.nan_to_num(data)
        # assert data
        data = (data-data.min())/(data.max()-data.min())
        data = data*255
        # print(data.min(),data.max())
        tensor = torch.tensor(data, dtype=torch.float32).unsqueeze(0)
        return self.transform(tensor).squeeze(0)

    def calculate_pet_mean(pet_path,inc_ind_mat,pth_dir):
        pet_sum = None
        num = 0
        for i,path_nii in enumerate(pet_path):
            if inc_ind_mat[i,1]==1:
                path = os.path.join(pth_dir,os.path.basename(path_nii).replace(".nii.gz",".pth"))
                pet = torch.load(path,weights_only=True)
                if pet_sum is None:
                    pet_sum = torch.zeros_like(pet)
                pet_sum = pet + pet_sum
                num = num+1
        pet_mean = pet_sum/num
        return pet_mean

# ===================================================================================================
""" Mask Matrix Generation based on given missing rate """

def make_mask_mat(num_samples, missing_rate=0.5, s=0, V=3):
    """
    Generates a mask matrix to simulate missing data based on the specified missing rate.
    Args:
        num_samples (int): Total number of samples.
        missing_rate (float): Proportion of missing data, e.g., 0.5.
        s (int): Random seed for reproducibility.
        V (int): Number of views or features.
    Returns:
        splitInd (numpy.ndarray): A binary matrix indicating missing data (0 for missing, 1 for present).
    """
    # Initialize the mask matrix with all ones
    splitInd = np.ones((num_samples, V), dtype=int)
    # Create a list to store random permutations of indices
    indCell = [None] * V
    # Calculate the number of elements to be marked as missing
    delNum = int(np.floor(num_samples * missing_rate))
    # Set random seed
    random.seed(s)
    np.random.seed(s)

    # Generate random permutations and initialize the mask matrix
    for i in range(V):
        indCell[i] = np.random.permutation(num_samples)
        splitInd[indCell[i][:delNum], i] = 0

    # Counter to track the next index to switch to 0 for each view
    counter = np.array([delNum + 1] * V)

    # Ensure no row in the mask matrix is entirely zero
    while True:
        zerosInd = np.where(np.sum(splitInd, axis=1) == 0)[0]
        if zerosInd.size == 0:
            break
        else:
            i = random.randint(0, V - 1)
            splitInd[zerosInd[0], i] = 1
            if counter[i] < num_samples:  # Check to avoid index errors
                splitInd[indCell[i][counter[i]], i] = 0
                counter[i] += 1
    return splitInd

# ===================================================================================================

def _read_bio_and_scale(bio_list,scale_list,fill_value =0):
    new_scale_list= []
    new_biomarker_list = []
    inc_bio_mat = np.ones([len(bio_list)])
    inc_sca_mat= np.ones([len(scale_list)])
    inc_scabit_mat= np.ones([len(scale_list),29])
    for i,bio in enumerate(bio_list):
        new_biomarker_list.append([x if x is not None else fill_value for x in bio])
        if all(x is None for x in bio):
            inc_bio_mat[i] = 0.
    for i,scales in enumerate(scale_list):
        new_scale_list.append([x if x is not None else fill_value for x in scales])
        if all(x is None for x in scales):
            inc_sca_mat[i] = 0.
        inc_scabit_mat[i] = np.array([1.0 if x is not None else 0. for x in scales])
    
    new_biomarker_list = _standardscaler(new_biomarker_list)
    new_scale_list = _standardscaler(new_scale_list)
    return (new_biomarker_list,new_scale_list,inc_bio_mat,inc_sca_mat,inc_scabit_mat)

def _standardscaler(data):
    scaler=StandardScaler()
    mean_var=scaler.fit(data)
    normed_data = scaler.transform(data)
    return normed_data

def create_balanced_index_evenly(labels, s):
    def _remove_zero_values(class_counts):
        filtered_class_counts = {key: value for key, value in class_counts.items() if len(value) > 0}
        return filtered_class_counts
    
    def _updata_remian_pool(class_indices):
        if class_indices == {}:
            return {}
        total_num = {}
        for key in class_indices.keys():
            total_num[key] = len(class_indices[key])
        min_count = min(total_num.values())
        cur_insert_num = {key: round(count / min_count) for key, count in total_num.items()}
        return cur_insert_num
    # Generate an array of indices and shuffle them
    indices = list(range(len(labels)))
    random.seed(s)
    random.shuffle(indices)
    shuffled_labels = [labels[i] for i in indices]
    classes = np.unique(np.array(labels))
    
    # Retrieve indices of positive and negative labels based on the shuffled labels
    class_indices = {}
    for cls in classes: 
        class_indices[cls] = [i for i, label in enumerate(shuffled_labels) if label == cls] 
    
    # Calculate the interval for inserting positive labels
    cur_insert_num = _updata_remian_pool(class_indices)
    
    # Create a new list of balanced indices
    balanced_indices = []
    while len(cur_insert_num.keys()) > 0: 
        for key in cur_insert_num.keys():
            balanced_indices.extend(class_indices[key][:cur_insert_num[key]])
            class_indices[key] = class_indices[key][cur_insert_num[key]:]
        class_indices = _remove_zero_values(class_indices)
        cur_insert_num = _updata_remian_pool(class_indices)
    
    # Map the indices back to the original array
    original_order_indices = [indices[i] for i in balanced_indices]
    return original_order_indices

# ===================================================================================================

def get_mix_missing_paired_dataset_5folds(mode='ADCN', data_excel_path='',
    pth_dir=None, missing_rate=0.5, imgfill="zero", tabfill="zero", s=0,
    RAMDON_DATASETS_TEST = False
    ):
    """
    Generates a dataset for 5-fold cross-validation with missing data simulation.

    Args:
        mode (str): Mode of operation, e.g., 'ADCN'. Used to determine how data is read from the Excel file.
        data_excel_path (str): Path to the Excel file containing the dataset information.
        pth_dir (str, optional): Directory containing preprocessed image files. Defaults to None.
        missing_rate (float): Proportion of missing data to simulate. Defaults to 0.5.
        imgfill (str): Method for filling missing image data. Options are "zero" or "mean". Defaults to "zero".
        tabfill (str): Method for filling missing tabular data. Options are "zero". Defaults to "zero".
        s (int): Random seed for reproducibility. Defaults to 0.

    Returns:
        list: A list of tuples, where each tuple contains the training, validation, and test datasets for one fold.
    """

    if RAMDON_DATASETS_TEST:
        # Generate random dataset
        print("\nGenerating random dataset...\n")

        np.random.seed(s)
        torch.manual_seed(s)
        # Simulate dataset dimensions
        num_samples = 10  # Total number of samples
        num_features = 29  # Number of tabular features
        img_shape = (1, 128, 128, 128)  # Shape of MRI and PET images (C, H, W, D)
        # Generate random labels
        random_labels = np.random.randint(0, 2, size=num_samples)  # Binary labels
        # Generate random mask matrices
        random_inc_ind_mat = np.random.randint(0, 2, size=(num_samples, 4))  # Mask for missing data
        random_inc_scabit_mat = np.random.randint(0, 2, size=(num_samples, num_features))  # Mask for scale data
        # Generate random data
        random_mri_data = torch.rand((num_samples,) + img_shape)  # Random MRI data
        random_pet_data = torch.rand((num_samples,) + img_shape)  # Random PET data
        random_biomarker_data = torch.rand((num_samples, 3))  # Random biomarker data
        random_scale_data = torch.rand((num_samples, num_features))  # Random scale data
        # Create random datasets
        random_datasets = []
        for _ in range(5):  # Simulate 5 folds
            train_dataset = [(random_mri_data[i], random_pet_data[i], random_biomarker_data[i],
                              random_scale_data[i], random_labels[i], random_inc_ind_mat[i],
                              random_inc_scabit_mat[i]) for i in range(num_samples)]
            val_dataset = train_dataset  # Use the same random data for validation
            test_dataset = train_dataset  # Use the same random data for testing
            random_datasets.append((train_dataset, val_dataset, test_dataset))

        print("Done!")
        print("\nADNI dataset not detected. Random data simulation will be used by default.\n")

        return random_datasets

    # Read all dataset information from the Excel file using the specified mode
    all_info = Excel_data_reader(data_excel_path, mode=mode).getInfo()

    # Extract labels from the dataset information
    labels = all_info[0]

    # Set the random seed for reproducibility
    np.random.seed(s)

    # Create balanced indices for the dataset to ensure class balance
    all_indices = create_balanced_index_evenly(labels, s)

    # Generate indices for 5-fold cross-validation
    folds = generate_5_fold_indices(all_indices, s)

    # Initialize a list to store datasets for each fold
    datasets = []

    # Iterate over each fold to create training, validation, and test datasets
    for i, (train_ind, val_ind, test_ind) in enumerate(folds):
        # Generate missing data masks for training, validation, and test sets
        inc_ind_mat_train = make_mask_mat(len(train_ind), missing_rate, s)
        inc_ind_mat_val = make_mask_mat(len(val_ind), missing_rate, s)
        inc_ind_mat_test = make_mask_mat(len(test_ind), missing_rate, s)

        # Create datasets for training, validation, and testing
        train_dataset = Medical_Image_and_Table_Dataset(train_ind, all_info, pth_dir, inc_ind_mat_train, imgfill=imgfill, tabfill=tabfill)
        val_dataset = Medical_Image_and_Table_Dataset(val_ind, all_info, pth_dir, inc_ind_mat_val, imgfill=imgfill, tabfill=tabfill)
        test_dataset = Medical_Image_and_Table_Dataset(test_ind, all_info, pth_dir, inc_ind_mat_test, imgfill=imgfill, tabfill=tabfill)

        # Append the datasets for this fold to the list
        datasets.append((train_dataset, val_dataset, test_dataset))

        # Calculate and print class distributions for training, validation, and test sets
        train_labels = [labels[idx] for idx in train_ind]
        class_counts = {cls: train_labels.count(cls) for cls in set(train_labels)}
        val_labels = [labels[idx] for idx in val_ind]
        class_counts2 = {cls: val_labels.count(cls) for cls in set(val_labels)}
        test_labels = [labels[idx] for idx in test_ind]
        class_counts3 = {cls: test_labels.count(cls) for cls in set(test_labels)}
        print(f"Fold {i} - train: {class_counts}; val: {class_counts3}; test: {class_counts2}")

    # Return the list of datasets for all folds
    return datasets
# ===================================================================================================


if __name__ == "__main__":
    
    pth_dir = '/data/queyuanxi/Datasets/data_pth128'
    data_excel_path = 'filtered_ADNI.xlsx'

    datasets = get_mix_missing_paired_dataset_5folds(
        mode='ADCN',
        data_excel_path=data_excel_path, pth_dir=pth_dir,
        missing_rate=0.5,
        imgfill=None
    )

    for fold_i, d in enumerate(datasets):
        
        train_dataset, val_dataset, test_dataset = d
        
        data_loader_train = torch.utils.data.DataLoader(train_dataset, batch_size=10, shuffle=True)
        data_loader_valid = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)
        data_loader_test = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)

        print('\n\n\n\n')

        print(f"Fold {fold_i}:")
        print(f"Train DataLoader: {len(data_loader_train)} batches")
        print(f"Validation DataLoader: {len(data_loader_valid)} batches")
        print(f"Test DataLoader: {len(data_loader_test)} batches")

        for i, (imgdata, scadata, biodata, label, path, inc_idx_mat, inc_scabit_mat) in enumerate(data_loader_train):
            print(f"Batch {i}:")
            print(f"Image data shape: {imgdata.shape}") # (batch_size, 2, H, W, D)
            print(f"Scale data shape: {scadata.shape}") # (batch_size, 29)
            print(f"Biomarker data shape: {biodata.shape}") # (batch_size, 3)
            print(f"Label shape: {label.shape}") # (batch_size,)
            print(f"Incidence index matrix shape: {inc_idx_mat.shape}") # (batch_size, 4)
            print(f"Incidence scale bit matrix shape: {inc_scabit_mat.shape}") # (batch_size, 29)
            print(inc_scabit_mat) # (batch_size, 29)
            break