#================================================================================================
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
#================================================================================================
import torch
import torch.nn as nn
from tqdm import tqdm
import os
import numpy as np
#================================================================================================
'''
nvidia-smi
python HSFE_Mamba_1M.py --device 0
nohup python HSFE_Mamba_1M.py --device 0 > /dev/null 2>&1 &
'''      
#================================================================================================
batch_size = 20
#================================================================================================
task_default = "ADCN"  # ADCN, ADMCI, MCICN
model_type = 'HAD' # HAD
missing_rate = 0.0
epoch_size = 50
img_type_list = ['MRI', 'PET'] # 'MRI', 'PET'
mamba_type_list = [
    'HMamba_3S',
    'HMamba_3S_noneCA',
    'Mamba_ToM',
    'Mamba_VM3D_3s',
]
other_info = ''
Fold_mask = []
opt_lr = 1e-4
#================================================================================================
torch.autograd.set_detect_anomaly(True)
#================================================================================================
from _HAD.HSFE import get_HSFE_Net
from dataloader.dataloader_4M import get_mix_missing_paired_dataset_5folds
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score, precision_score
#================================================================================================
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--device", type=int, default=5)
args = parser.parse_args()
device_num_default = args.device
#================================================================================================
from __Settings__.config import IMG_PATH, TABLE_PATH, RAMDON_DATASETS_TEST
#================================================================================================

s = 0
np.random.seed(s)
torch.manual_seed(s)
torch.random.manual_seed(s)
torch.cuda.manual_seed(s)
torch.cuda.manual_seed_all(s)
#================================================================================================
task = task_default
device_num = device_num_default
epoch_size = epoch_size

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True
#================================================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(device_num)
#================================================================================================
num_workers = 8
pin_memory = True
#================================================================================================
datasets = get_mix_missing_paired_dataset_5folds(mode=task,
    data_excel_path=TABLE_PATH, pth_dir=IMG_PATH,
    missing_rate=missing_rate,
    imgfill="zero",
    tabfill="zero",
    s = s,
    RAMDON_DATASETS_TEST = RAMDON_DATASETS_TEST,
)
#================================================================================================
if task == 'ADCN': # {1:938, 0:360}
    class_counts = {1: 938, 0: 360}
elif task == 'ADMCI': # {1:1037, 0:360}
    class_counts = {1: 1037, 0: 360}
elif task == 'MCICN':   # {1:938, 0:1037}
    class_counts = {1: 938, 0: 1037}
class_weights = {class_id: 1.0 / torch.log(1 + torch.tensor(count)) for class_id, count in class_counts.items()}
weights = torch.tensor([class_weights[0], class_weights[1]])
criterion = nn.CrossEntropyLoss(weight=weights).to(device)
# #================================================================================================

def val_or_test(model, data_loader_test, fold_i, epo, 
        loss = -1, isTest=False, res_file_name='',
    ):
    model.eval()

    with torch.no_grad():
        
        all_labels = []
        all_logits = [] 

        all_zs = []
        all_mask_mat = []

        for imgdata, scadata, biodata, label, path, inc_idx_mat, inc_scabit_mat in data_loader_test:
            #================================================================================================
            img_mri = imgdata[:, 0:1, :, :, :].float().to(device) / 1.0 # [N, 1, H, W, D]
            img_pet = imgdata[:, 1:2, :, :, :].float().to(device) / 1.0 # [N, 1, H, W, D]
            tab_bio = biodata.float().to(device)
            tab_sca = scadata.float().to(device)
            mask_mat = inc_idx_mat.float().to(device)
            #================================================================================================
            label = label.to(device) 
            img = img_mri if img_type == 'MRI' else img_pet
            mask_i = 0 if img_type == 'MRI' else 1
            #================================================================================================
            
            if inc_idx_mat[:, mask_i].sum() == 0:
                continue
            match_idx = inc_idx_mat[:, mask_i].nonzero(as_tuple=True)[0]
            img = img[match_idx]
            label = label[match_idx]
            
            if model_type == 'HAD':
                y, z = model(img)
            else:
                y = model(img)
            #================================================================================================
            all_labels.extend(label.cpu().numpy())
            all_logits.append(y.detach().cpu()) 
            all_mask_mat.extend(mask_mat.cpu())
            if model_type == 'HAD':
                all_zs.extend(y.cpu().numpy())
            #================================================================================================


        all_logits = torch.cat(all_logits, dim=0)

        # ========================================================================
        probs = torch.softmax(all_logits, dim=1).numpy()
        # ========================================================================
        
        positive_probs = probs[:, 1]
        predictions = (positive_probs >= 0.5).astype(int)

        acc = accuracy_score(all_labels, predictions)
        sen = recall_score(all_labels, predictions)
        spe = recall_score(all_labels, predictions, pos_label=0)
        f1 = f1_score(all_labels, predictions)
        auc = roc_auc_score(all_labels, positive_probs)

    model.train()

    if isTest:
        print(f'Test auc: {auc:.4f}, f1: {f1:.4f}')
        with open(res_file_name, 'a') as f:
            f.write(f'\nbest_epo: {epo + 1}\n')
            f.write(f'{fold_i+1}: {acc:.4f}, {sen:.4f}, {spe:.4f}, {f1:.4f}, {auc:.4f}\n')
    else:
        print(f'Val auc: {auc:.4f}, f1: {f1:.4f}')
        if ((epo + 1) % 1) == 0:
            with open(res_file_name, 'a') as f:
                f.write(f'current loss: {loss:.4f}\n')
                f.write(f'Fold{fold_i+1}_Epo{epo + 1}: = {acc:.4f}, {sen:.4f}, {spe:.4f}, {f1:.4f}, {auc:.4f}\n')

    return auc + f1

#================================================================================================

def main(datasets, mamba_type, img_type='MRI'):
    #================================================================================================
    print('-------------------')
    print(f'Model: {model_type}')
    print(f"task: {task}")
    print(f"img_type: {img_type}")
    print(f"epoch_size: {epoch_size}")
    print(f"missing_rate: {missing_rate}")
    print(f"device: {device_num_default}")
    print(f'mamba_type: {mamba_type}')
    if other_info != '':
        print(f"other_info: {other_info}")
    print('-------------------')
    #================================================================================================
    """Save Setting"""
    res_file_name = f'res_1M/{img_type}/{epoch_size}/{mamba_type}_{task}{missing_rate}_{other_info}.txt'
    res_dir = os.path.dirname(res_file_name)
    if not res_dir:
        res_dir = "result"  
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)
    #================================================================================================
    for fold_i, (train_dataset, val_dataset, test_dataset) in enumerate(datasets):

        if (fold_i + 1) in Fold_mask:
            continue
        print(f"\n\nFold {fold_i + 1}\n")
        #================================================================================================
        best_model, best_auc, best_epo = None, None, None
        #================================================================================================
        model = get_HSFE_Net(Mtype=mamba_type).to(device)
        #================================================================================================
        optimizer = torch.optim.Adam(model.parameters(), lr=opt_lr)
        #================================================================================================
        data_loader_train = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        data_loader_valid = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        data_loader_test = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        #================================================================================================
        for epoch in range(epoch_size):
            model.train()
            loss_all = 0.0
            with tqdm(total=len(data_loader_train), desc=f"Epoch {epoch+1}/{epoch_size}", unit="batch") as pbar:
                for i, (data, scadata, biodata, label, path, inc_idx_mat, inc_scabit_mat) in enumerate(data_loader_train):
                    #================================================================================================
                    """mask_mat[mri, pet, sca, bio]"""
                    #================================================================================================
                    img_mri = data[:, 0:1, :, :, :].to(device) / 1.0 # [N, 1, H, W, D]
                    img_pet = data[:, 1:2, :, :, :].to(device) / 1.0 # [N, 1, H, W, D]
                    label = label.to(device)
                    #================================================================================================
                    if img_type == 'MRI':
                        img = img_mri
                        mask_i = 0
                    elif img_type == 'PET':
                        img = img_pet
                        mask_i = 1
                    #================================================================================================
                    if inc_idx_mat[:, mask_i].sum() == 0:
                        continue
                    match_idx = inc_idx_mat[:, mask_i].nonzero(as_tuple=True)[0]
                    img = img[match_idx]
                    label = label[match_idx]
                    #================================================================================================
                    if model_type == 'HAD':
                        outputs, _ = model(img)
                    else:
                        outputs = model(img)
                    #================================================================================================
                    loss_total = criterion(outputs, label)
                    loss_all += loss_total.item()
                    #================================================================================================
                    optimizer.zero_grad()
                    loss_total.backward()
                    optimizer.step()
                    #================================================================================================
                    pbar.update(1) 
                    #================================================================================================

            loss_all = loss_all / len(data_loader_train)

            print(f"Epoch [{epoch+1}/{epoch_size}], Loss: {loss_all:.4f}")
            auc = val_or_test(model, data_loader_valid, fold_i, epoch, loss=loss_all, 
                isTest=False, res_file_name=res_file_name,
            )
            if best_auc is None or auc > best_auc:
                best_auc = auc
                best_model = model.state_dict()
                best_epo = epoch

        #================================================================================================
        model.load_state_dict(best_model)
        val_or_test(model, data_loader_test, fold_i, best_epo, isTest=True, 
            res_file_name=res_file_name,
        )

if __name__ == "__main__":
    for name in mamba_type_list:
        for img_type in img_type_list:
            main(datasets, name, img_type)