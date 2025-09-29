from _HAD.HAD import HAD, HAD_Loss
# from _ShaSpec.ShaSpec import ShaSpec_4M, ShaSpec_Loss
# from _TriMF.TriMF import TriMF, TriMF_Loss
# from _LGMVCAT.LGMVCAT import LGMVCAT, LGMVCAT_Loss
# from _CM3T.CM3T import CM3T, CM3T_Loss
# from _GMD.GMD import GMD, GMD_Loss
# from _Adapted.Adapted import Adapted, Adapted_Loss

Model_dict = {
    'HAD': HAD,
    # 'ShaSpec': ShaSpec_4M,
    # 'TriMF': TriMF,
    # 'LGMVCAT': LGMVCAT,
    # 'CM3T': CM3T,
    # 'GMD': GMD,
    # 'Adapted': Adapted,
}

LossFunction_dict = {
    'HAD': HAD_Loss,
    # 'ShaSpec': ShaSpec_Loss,
    # 'TriMF': TriMF_Loss,
    # 'LGMVCAT': LGMVCAT_Loss,
    # 'CM3T': CM3T_Loss,
    # 'GMD': GMD_Loss,
    # 'Adapted': Adapted_Loss,
}

from dataloader.dataloader_4M import get_mix_missing_paired_dataset_5folds
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score

# =================================================================================================
import sys
import traceback

def global_exception_handler(exc_type, exc_value, exc_traceback):
    # Get the complete error message (including stack trace)
    error_msg = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
  
    # Write the error to a file (append mode)
    with open("error.txt", "a", encoding="utf-8") as f:
        f.write(f"【ERROR OCCURRED】\n{error_msg}\n")
  
    # Optional: Print the error to the console as well
    sys.__excepthook__(exc_type, exc_value, exc_traceback)

# Override the global exception hook
sys.excepthook = global_exception_handler
# =================================================================================================


from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
import os
import torch



def vis(all_labels, all_zs, all_mask_mat, other_info):
    '''
    all_zs: [N, 4, 1024]
    all_mask_mat: [N, 4]
    all_labels: [N, ]: 0或1
    '''
    all_labels = np.array(all_labels)
    all_zs = np.array(all_zs)  # [N, 4, 1024]
    all_mask_mat = np.array(all_mask_mat)  # [N, 4]

    # all_labels，all_zs，all_mask_mat 
    # =========================================================
    '''                labels, zs, mask                     '''
    # =========================================================
    if not os.path.exists('vis_zs_data_cur'):
        os.makedirs('vis_zs_data_cur')
    np.savez(f'vis_zs_data_cur/data_{other_info}.npz', 
            labels=all_labels, zs=all_zs, mask=all_mask_mat)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))  # Create a 2x2 grid of subplots

    for i in range(4):
        # Filter data where mask_mat is 1 for the current feature group
        mask = all_mask_mat[:, i] == 1
        filtered_zs = all_zs[mask, i, :]  # [M, 1024]
        filtered_labels = np.array(all_labels)[mask]  # [M, ]

        # Apply t-SNE to reduce dimensionality to 2D
        tsne = TSNE(n_components=2, random_state=0)
        try:
            reduced_zs = tsne.fit_transform(filtered_zs)  # [M, 2]
        except:
            reduced_zs = np.zeros((filtered_zs.shape[0], 2))  # If t-SNE fails, use zeros

        # Plot the t-SNE results on the corresponding subplot
        ax = axes[i // 2, i % 2]
        for label in np.unique(filtered_labels):
            label_mask = filtered_labels == label
            ax.scatter(reduced_zs[label_mask, 0], reduced_zs[label_mask, 1], label=f'Label {label}', alpha=0.6)

        ax.set_title(f't-SNE Visualization for Feature Group {i + 1}')
        ax.set_xlabel('t-SNE Dimension 1')
        ax.set_ylabel('t-SNE Dimension 2')
        ax.legend()

    plt.tight_layout()
    plt.savefig(f'vis_img/ft_vis_{other_info}.png')  

def get_all_scores(y, labels):
    y = torch.cat(y, dim=0)  # [N, C]
    positive_probs = torch.softmax(y, dim=1).numpy()[:, 1]
    predictions = (positive_probs >= 0.5).astype(int)
    acc = accuracy_score(labels, predictions)
    sen = recall_score(labels, predictions)            
    spe = recall_score(labels, predictions, pos_label=0)  
    f1 = f1_score(labels, predictions)
    auc = roc_auc_score(labels, positive_probs)
    return [acc, sen, spe, f1, auc]

def store_ft_scores(fold_i, epoch, ft_scores, other_info = ''):
    data_file_name = f'vis_data/auc_info_{other_info}.txt'
    if not os.path.exists('vis_data'):
        os.makedirs('vis_data')
    parent_dir = os.path.dirname(data_file_name)
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir)
    with open(data_file_name, 'a') as f:
        f.write(f'{fold_i+1}_{epoch + 1}:{ft_scores[0]:.4f}, {ft_scores[1]:.4f}, {ft_scores[2]:.4f}, {ft_scores[3]:.4f}, {ft_scores[4]:.4f}\n')

def store_loss(fold_i, epoch, loss_list, other_info = ''):
    data_file_name = f'vis_data/loss_info_{other_info}.txt' 
    if not os.path.exists('vis_data'):
        os.makedirs('vis_data')
    parent_dir = os.path.dirname(data_file_name)
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir)
    with open(data_file_name, 'a') as f:
        f.write(f'{fold_i+1}_{epoch + 1}:{loss_list[0]:.4f}, {loss_list[1]:.4f}, {loss_list[2]:.4f}, {loss_list[3]:.4f}, {loss_list[4]:.4f}\n')
