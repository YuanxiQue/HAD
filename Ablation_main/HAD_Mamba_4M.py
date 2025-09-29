#================================================================================================
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tqdm import tqdm
import argparse
#================================================================================================
'''
nvidia-smi
nohup python HAD_Mamba_4M.py --device_num 0 > /dev/null 2>&1 &
python HAD_Mamba_4M.py --device_num 0
'''
#================================================================================================
''' # =============================== # Training Setting # =============================== # '''

model_type = "HAD"

task_default_list = [

    # task, missing_rate, LAMBA, GAMMA, T, epoch_size, Fold_mask, mambablock

    ["ADCN", 0.5, 1e2, 1e2, 0.2, 30, [], 'HMamba_3S'],
    ["ADMCI", 0.5, 1e4, 1e6, 0.2, 30, [], 'HMamba_3S'],
    ["MCICN", 0.5, 1e-1, 1e-3, 0.2, 30, [], 'HMamba_3S'],

    ["ADCN", 0.5, 1e2, 1e2, 0.2, 30, [], 'HMamba_3S_noneCA'],
    ["ADMCI", 0.5, 1e4, 1e6, 0.2, 30, [], 'HMamba_3S_noneCA'],
    ["MCICN", 0.5, 1e-1, 1e-3, 0.2, 30, [], 'HMamba_3S_noneCA'],

    ["ADCN", 0.5, 1e2, 1e2, 0.2, 30, [], 'Mamba_ToM'],
    ["ADMCI", 0.5, 1e4, 1e6, 0.2, 30, [], 'Mamba_ToM'],
    ["MCICN", 0.5, 1e-1, 1e-3, 0.2, 30, [], 'Mamba_ToM'],

    ["ADCN", 0.5, 1e2, 1e2, 0.2, 30, [], 'Mamba_VM3D_3s'],
    ["ADMCI", 0.5, 1e4, 1e6, 0.2, 30, [], 'Mamba_VM3D_3s'],
    ["MCICN", 0.5, 1e-1, 1e-3, 0.2, 30, [], 'Mamba_VM3D_3s'],

]

other_info = 'Train0427' # File_Name

#================================================================================================
''' Default Setting '''

ramdon_seed = 0
batch_size = 10
Epoch_size = 30
opt_lr = 1e-3
Fold_mask = []

T_default = 0.2
GAMMA = 1e2
LAMBA = 1e2
DIM = 1024

IS_VIS = False
IS_WRITE = False
#================================================================================================
from __Settings__.Models_4M import *
from __Settings__.config import IMG_PATH, TABLE_PATH, RAMDON_DATASETS_TEST
#================================================================================================
Model = Model_dict[model_type]
LFClass = LossFunction_dict[model_type]
#================================================================================================
import torch
torch.autograd.set_detect_anomaly(True)
parser = argparse.ArgumentParser(description='HMCA')
parser.add_argument('--device_num', type=int, default=0)
args = parser.parse_args()
device_num = args.device_num
#================================================================================================

np.random.seed(ramdon_seed)
torch.manual_seed(ramdon_seed)
torch.random.manual_seed(ramdon_seed)
torch.cuda.manual_seed(ramdon_seed)
torch.cuda.manual_seed_all(ramdon_seed)
#================================================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(device_num)
#================================================================================================
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True
#================================================================================================
num_workers = 8
is_Pin_Memory = True
#================================================================================================
cur_task, cur_missing_rate = None, None
#================================================================================================

def val_or_test(model, data_loader_test, fold_i, epo, 
        loss = -1, isTest=False, res_file_name='',
        is_visualize=True,
        is_Train=False,
    ):
    model.eval()
    with torch.no_grad():
        
        y_All = []
        all_labels = []
        all_zs = []
        all_mask_mat = []

        for imgdata, scadata, biodata, label, path, inc_idx_mat, inc_scabit_mat in data_loader_test:
            #================================================================================================
            img_mri = imgdata[:, 0:1, :, :, :].float().to(device)  # [N, 1, H, W, D]
            img_pet = imgdata[:, 1:2, :, :, :].float().to(device)  # [N, 1, H, W, D]
            tab_bio = biodata.float().to(device)
            tab_sca = scadata.float().to(device)
            mask_mat = inc_idx_mat.long().to(device)
            #================================================================================================
            label = label.to(device) 
            x = (img_mri, img_pet, tab_sca, tab_bio, mask_mat)
            #================================================================================================
            y_fin, xs_list, xr_list, zs, res_other, y_own, y_con = model(x)
            #================================================================================================
            all_labels.extend(label.cpu().numpy())
            
            y_All.append(y_fin.detach().cpu()) 

            all_zs.extend(zs.cpu())
            all_mask_mat.extend(mask_mat.cpu())
            #================================================================================================   
    
    model.train()
    #================================================================================================
    """Feature visualization"""
    if is_visualize:
        vis(all_labels, all_zs, all_mask_mat, other_info)
    #================================================================================================
    
    """Store all information"""
    acc, sen, spe, f1, auc = get_all_scores(y_All, all_labels)

    print(f'Total AUC: {auc:.4f}, F1: {f1:.4f}, ACC: {acc:.4f}, SEN: {sen:.4f}, SPE: {spe:.4f}')
    if isTest:
        with open(res_file_name, 'a') as f:
            f.write(f'\nbest_epo: {epo + 1}\n')
            f.write(f'{fold_i+1}: {acc:.4f}, {sen:.4f}, {spe:.4f}, {f1:.4f}, {auc:.4f}\n')

    return [
        # auc + f1,
        (auc + f1 + acc + sen + spe) / 5,
        None,
    ]
    #================================================================================================

#================================================================================================

def main(task, missing_rate, gamma=GAMMA, lamda=LAMBA, T=T_default, epoch_size = Epoch_size, Fold_mask = Fold_mask, Mtype=None):

    #================================================================================================
    """Print Setting"""
    print('-------------------')
    print(f'Model: {model_type}')
    print(f"task: {task}")
    print(f"epoch_size: {epoch_size}")
    print(f"missing_rate: {missing_rate}")
    print(f"device: {device_num}")
    if other_info != '':
        print(f"other_info: {other_info}")
    print('-------------------')
    #================================================================================================
    """Save Path"""
    if other_info == '':
        res_file_name = f'res_4M/{task}/{str(missing_rate)}/HMCA.txt'
    else:
        res_file_name = f'res_4M/{task}/{str(missing_rate)}/HMCA_{other_info}.txt'
    
    res_dir = os.path.dirname(res_file_name)
    if not res_dir:
        res_dir = "result"  
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)
    #================================================================================================
    """Dataset Init"""
    datasets = get_mix_missing_paired_dataset_5folds(mode=task,
        data_excel_path=TABLE_PATH, pth_dir=IMG_PATH,
        missing_rate=missing_rate,
        imgfill="zero",
        tabfill="zero",
        s = ramdon_seed,
        RAMDON_DATASETS_TEST = RAMDON_DATASETS_TEST,
    )
    #================================================================================================
    """Sample Weights"""
    # ADCN{1:948, 0:360} ADMCI{1:1037, 0:360} MCICN{1:948, 0:1037} from table statistics
    if task == 'ADCN': # {1:948, 0:360}
        class_counts = {1: 948, 0: 360}
    elif task == 'ADMCI': # {1:1037, 0:360}
        class_counts = {1: 1037, 0: 360}
    elif task == 'MCICN':   # {1:948, 0:1037}
        class_counts = {1: 948, 0: 1037}
    class_weights = {class_id: 1.0 / torch.log(1 + torch.tensor(count)) for class_id, count in class_counts.items()}
    weights = torch.tensor([class_weights[0], class_weights[1]])
    lossFunction = LFClass(gamma = gamma, lamda = lamda, weights=weights).to(device)
    #================================================================================================
    """5CV Training"""
    for fold_i, (train_dataset, val_dataset, test_dataset) in enumerate(datasets):

        if (fold_i+1) in Fold_mask:
            continue
        print(f"\n\nFold {fold_i + 1}\n")
        #================================================================================================
        best_model_state, best_score, best_epo = None, None, None
        #================================================================================================
        model = Model(AE_input_dim=DIM, T=T, Mtype=Mtype).to(device)
        #================================================================================================
        optimizer = torch.optim.Adam(model.parameters(), lr=opt_lr)
        #================================================================================================
        data_loader_train = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers,
            pin_memory=is_Pin_Memory,
        )
        data_loader_valid = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            pin_memory=is_Pin_Memory,
        )
        data_loader_test = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            pin_memory=is_Pin_Memory,
        )
        epoch = 0
        #================================================================================================
        for epoch in range(epoch_size):
            loss_static_list = np.zeros(5)
            num_batches = len(data_loader_train)
            model.train()
            with tqdm(total=len(data_loader_train), desc=f"Epoch {epoch+1}/{epoch_size}", unit="batch") as pbar:
                for i, (imgdata, scadata, biodata, label, path, inc_idx_mat, inc_scabit_mat) in enumerate(data_loader_train):
                    #================================================================================================
                    """"""                 """mask_mat[mri, pet, sca, bio]"""
                    #================================================================================================
                    img_mri = imgdata[:, 0:1, :, :, :].float().to(device) # [N, 1, H, W, D]
                    img_pet = imgdata[:, 1:2, :, :, :].float().to(device) # [N, 1, H, W, D]
                    tab_bio = biodata.float().to(device)
                    tab_sca = scadata.float().to(device)
                    mask_mat = inc_idx_mat.long().to(device)
                    #================================================================================================
                    label = label.to(device) 
                    #================================================================================================
                    outputs = model((img_mri, img_pet, tab_sca, tab_bio, mask_mat))
                    #================================================================================================
                    loss_total, ownloss, conloss, selfrecon, crossrecon = lossFunction(
                        outputs, label, mask_mat, epoch=epoch
                    )
                   
                    loss_static_list[0] += loss_total.item()
                    loss_static_list[1] += ownloss.item()
                    loss_static_list[2] += conloss.item()
                    loss_static_list[3] += selfrecon.item()
                    loss_static_list[4] += crossrecon.item()
        
                    #================================================================================================
                    optimizer.zero_grad()
                    loss_total.backward()
                    optimizer.step()
                    #================================================================================================
                    pbar.update(1) 
                    #================================================================================================
            
            #================================================================================================
            """Print Loss Info"""
            loss_static_list = loss_static_list / num_batches
            print(f"\nTotal: {loss_static_list[0]:.4f}, own: {loss_static_list[1]:.4f}, con: {loss_static_list[2]:.4f},\
            self: {loss_static_list[3]:.4f}, cross: {loss_static_list[4]:.4f} \n")            
            model.print_weights()
            #================================================================================================
            """Get Validation Score & Update Best Model"""
            score, ft_scores = val_or_test(model, data_loader_valid, fold_i, 
                epoch, loss = loss_static_list[0], 
                res_file_name=res_file_name,
                is_visualize=IS_VIS,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_model_state = model.state_dict()
                best_epo = epoch
            #================================================================================================
            if IS_WRITE:
                '''
                loss_static_list: [total loss, unique classification, shared classification, 
                self-reconstruction, cross-reconstruction]
                ''' 
                store_loss(fold_i, epoch, loss_static_list, other_info)
                store_ft_scores(fold_i, epoch, ft_scores, other_info)
            #================================================================================================
            
        #================================================================================================
        # Test the best model
        model.load_state_dict(best_model_state)
        val_or_test(model, data_loader_test, fold_i, best_epo, 
            isTest=True, res_file_name=res_file_name, is_visualize=False)
        #================================================================================================

    torch.cuda.empty_cache()

#================================================================================================

if __name__ == "__main__":
    for parms in task_default_list:
        task, missing_rate, LAMBA, GAMMA, T, epoch_size, Fold_mask, Mtype = parms
        main(task, missing_rate, lamda=LAMBA, gamma=GAMMA, T=T, epoch_size=epoch_size, Fold_mask=Fold_mask, Mtype=Mtype)