#================================================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
#================================================================================================
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#================================================================================================
try:
    from .TableMLP import BioNet, ScaNet
    from .HSFE import get_HSFE_Net
except:
    from _HAD.TableMLP import BioNet, ScaNet
    from _HAD.HSFE import get_HSFE_Net
#===============================================================================================
LAMBA = 1e2
GAMMA = 1e2
T_default = 0.2
DIM = 1024 # 512, 1024, 2048
#================================================================================================

class CrossAE_Loss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, X, X_r, mask_mat):
        """
        Args:
            X (Tensor): Input features [B, num_mod, D]
            X_r (Tensor): Reconstructed features [B, num_mod, num_mod, D]
            mask_mat (Tensor): Modality missing mask [B, num_mod], 1=present, 0=missing
        Returns:
            tuple: (self_loss, cross_loss)
        """
        B, num_mod, D = X.shape
        device = X.device
      
        # Extract diagonal elements: each decoder reconstructing its own input [B, num_mod, D]
        X_r_diag = torch.diagonal(X_r, dim1=1, dim2=2).permute(0, 2, 1)

        # Calculate reconstruction error and apply modality mask
        recon_diff = nn.functional.mse_loss(X.detach(), X_r_diag)  # [B, num_mod, D]
        recon_mask = mask_mat.unsqueeze(-1)  # [B, num_mod, 1]
        self_loss = (recon_diff * recon_mask).sum() / (recon_mask.sum() * D + 1e-8)

        # Expand input to match decoder output dimensions [B, num_mod, num_mod, D]
        X_expanded = X.unsqueeze(1).expand(-1, num_mod, -1, -1)

        # Calculate all cross differences [B, num_mod, num_mod, D]
        cross_diff = nn.functional.mse_loss(X_expanded.detach(), X_r)
      
        # Create cross mask: exclude diagonal (j≠i) and both modalities must be present (i present and j present)
        eye_mask = (1 - torch.eye(num_mod, device=device)).unsqueeze(0).unsqueeze(-1)  # [1, num_mod, num_mod, 1]
        valid_mask = (mask_mat.unsqueeze(2) * mask_mat.unsqueeze(1)).unsqueeze(-1)  # [B, num_mod, num_mod, 1]
        cross_mask = eye_mask * valid_mask  # [B, num_mod, num_mod, 1]

        # Apply mask and compute cross loss
        cross_loss = (cross_diff * cross_mask).sum() / (cross_mask.sum() * D + 1e-8)

        return self_loss, cross_loss
    
class HAD_Loss(nn.Module):
    
    def __init__(self, lamda = LAMBA, gamma = GAMMA, weights = None, isOFC = True):

        super(HAD_Loss, self).__init__()
        self.AE_loss = CrossAE_Loss()
        if weights is None:
            self.CE_loss = nn.CrossEntropyLoss()
        else:
            self.CE_loss = nn.CrossEntropyLoss(weight=weights)
        self.lamda = lamda
        self.gamma = gamma
        self.isOFC = isOFC

    def forward(self, outputs, y_real, mask_mat):
        y_inference, X, X_r, z_list, res_other, y_pre_own_rev, y_pre_con = outputs
        # ==============================================================================
        loss_self, loss_cross  = self.AE_loss(X, X_r, mask_mat)
        # ==============================================================================
        if self.isOFC:
            loss_cls= self.CE_loss(0.5 * (y_pre_own_rev + y_pre_con), y_real)
        else:
            loss_cls = self.CE_loss(y_pre_con, y_real)
        # ==============================================================================        
        loss_total = loss_cls + self.lamda * loss_self + self.gamma * loss_cross
        # ==============================================================================
        return loss_total, loss_cls, loss_cls, loss_self, loss_cross

#================================================================================================

class CrossAE(nn.Module):

    def __init__(self,
                    feature_size = DIM, 
                    AEs_num = 4
                 ):
        super(CrossAE, self).__init__()

        self.AEs_num = AEs_num

        self.feature_size = feature_size
        
        self.encoders = nn.ModuleList([self._build_encoder() for _ in range(self.AEs_num)])
        self.decoders = nn.ModuleList([self._build_decoder() for _ in range(self.AEs_num)])

    def forward(self, x, is_test=False):

        x_list = torch.stack([x_i for x_i in x], dim=1)  # [B,4,Z]

        z_list = torch.stack([encoder(x_i) for encoder, x_i in zip(self.encoders, x)], dim=1)  # [B,4,Z]
       
        # cross AE reconstruction
        x_r = torch.stack([
                torch.stack([
                    self.decoders[j](z_list[:, i]) 
                    for i in range(self.AEs_num)
                ], dim=1)  
                for j in range(self.AEs_num)
            ], dim=1)  
        
        return x_list, x_r, z_list
    
    def _build_encoder(self):

        return nn.Sequential(
            nn.Linear(self.feature_size, self.feature_size // 2),
            nn.ReLU(),
            nn.Linear(self.feature_size // 2, self.feature_size // 4),
        )

    def _build_decoder(self):                                                                                                                                                                                                                                                                                                                                                                                                                                                                       

        return nn.Sequential(
            nn.Linear(self.feature_size // 4, self.feature_size // 2),
            nn.ReLU(),
            nn.Linear(self.feature_size // 2, self.feature_size),
        ) 

class Fusion(nn.Module):

    def __init__(self, AEs_num=4, T = T_default, isEta = True):
        super(Fusion, self).__init__()
        self.AEs_num = AEs_num
        self.eta = nn.Parameter(torch.zeros(AEs_num))  # Learnable weight parameters
        self.T = T
        self.epsilon = 1e-8
        self.isEta = isEta

    def forward(self, z, mask_mat):

        B, M, D = z.shape
        device = z.device
      
        # mask: [B, M, 1]
        mask = mask_mat.unsqueeze(-1).float().to(device)  # [B, M, 1]
      
        # score_i = M_i * α_i + (M_i - 1) * (1/ε)
        expanded_eta = self.eta.unsqueeze(0).expand(B, -1).unsqueeze(-1)  # [B, M, 1]
        weights = F.softmax(mask * expanded_eta + (mask - 1) * (1.0 / self.epsilon), dim=1)  # [B, M, 1]
      
        if self.isEta:
            weighted_features = z * weights  # [B, M, D]
        else:
            weighted_features = z
        z_fused = torch.sum(weighted_features, dim=1)  # [B, D]

        return z_fused

    def print_weights(self,):
        
        Fusion_weights = F.softmax(self.eta, dim=0).detach().cpu().numpy()
        Modals_weights = F.softmax(self.eta / self.T, dim=0).detach().cpu().numpy()
        rev_weights = F.softmax(self.get_eta_rev(), dim=0).detach().cpu().numpy()

        print("Fusion Weights:", [f'{w:.4f}' for w in Fusion_weights])
        print("Modals Weights:", [f'{w:.4f}' for w in Modals_weights])
        print("Rev Weights:", [f'{w:.4f}' for w in rev_weights]) 

    def get_eta_rev(self,):
        
        eta = (- self.weights_parm / self.T).detach().cpu().numpy()
        eta = (- self.eta).detach().cpu().numpy()
        
        return torch.tensor([w.item() for w in eta], device=self.eta.device)
    
    def get_rigorous_eta(self,):
        rigorous_eta = (self.eta / self.T).detach().cpu().numpy()
        return torch.tensor([w.item() for w in rigorous_eta], device=self.eta.device)
    
#================================================================================================

class HAD(nn.Module):

    def __init__(self, 
        AE_input_dim=DIM,
        T=T_default,
        Ctype='4Path',
        Mtype='HMamba_3S',
        isEta = True,
        isOFC = True,
        ):
        super(HAD, self).__init__()

        self.input_Z_dim = AE_input_dim // 4

        # stage1：backbone
        self.mri_model = get_HSFE_Net(AE_input_dim, Ctype, Mtype)
        self.pet_model = get_HSFE_Net(AE_input_dim, Ctype, Mtype)
        self.bio_model = BioNet(dim_hidden=AE_input_dim, is_Feature=True)
        self.sca_model = ScaNet(dim_hidden=AE_input_dim, is_Feature=True)

        # stage2：CrossAE & Fusion
        self.crossAE = CrossAE(feature_size=AE_input_dim)
        self.fusion_classifer = Fusion(T=T, isEta = isEta)

        # stage4：Classifier
        self.fc_fusion = nn.Sequential(
            nn.LayerNorm(self.input_Z_dim),
            nn.GELU(),
            nn.Linear(self.input_Z_dim, 2),
        )

        self.fc_Encoders = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(AE_input_dim),
                nn.GELU(),
                nn.Linear(AE_input_dim, 2),
            ) for _ in range(self.crossAE.AEs_num)
        ])
        self.epsilon = 1e-8 # for numerical stability
        self.isEta = isEta
        self.isOFC = isOFC

    def forward(self, x, is_test=False):

        img_mri, img_pet, tab_sca, tab_bio, mask_mat = x

        m1 = self.mri_model(img_mri) * mask_mat[:, 0].unsqueeze(-1)
        m2 = self.pet_model(img_pet) * mask_mat[:, 1].unsqueeze(-1)
        m3 = self.sca_model(tab_sca) * mask_mat[:, 2].unsqueeze(-1)
        m4 = self.bio_model(tab_bio) * mask_mat[:, 3].unsqueeze(-1)

        m_list_for_cross = [m1, m2, m3, m4]

        X, X_r, z_list = self.crossAE(m_list_for_cross, is_test=is_test)

        fused = self.fusion_classifer(z_list, mask_mat)

        own_res_list = [ 
            self.fc_Encoders[i](m) for i, m in enumerate([m1, m2, m3, m4])
        ]

        y_pre_stack = torch.stack(own_res_list, dim=1)  # [B, M, 2]

        # =================================================================================
        B, _ = mask_mat.shape        
        mask = mask_mat.unsqueeze(-1).float()  # [B, M, 1]
        # =================================================================================
        eta_rev_list = self.fusion_classifer.get_eta_rev()           
        weights = F.softmax(mask * eta_rev_list.unsqueeze(0).expand(B, -1).unsqueeze(-1) 
            + (mask - 1) * (1.0 / self.epsilon), dim=1)  # [B, M, 1]
        if self.isEta:
            y_pre_own_rev = (y_pre_stack * weights).sum(dim=1)
        else:
            y_pre_own_rev = (y_pre_stack).sum(dim=1)
        # =================================================================================
        eta_list_tau = self.fusion_classifer.get_rigorous_eta()   
        weights_tau = F.softmax(mask * eta_list_tau.unsqueeze(0).expand(B, -1).unsqueeze(-1) 
            + (mask - 1) * (1.0 / self.epsilon), dim=1)  # [B, M, 1]
        if self.isEta:
            y_pre_own_T = (y_pre_stack * weights_tau).sum(dim=1)
        else:
            y_pre_own_T = (y_pre_stack).sum(dim=1)
        # =================================================================================

        y_pre_con = self.fc_fusion(fused)

        if self.isOFC:
            res_fin = 0.5 * (y_pre_con + y_pre_own_T)  # [B, 2]
        else:
            res_fin = y_pre_con
        
        return [res_fin, X, X_r, z_list, own_res_list, y_pre_own_rev, y_pre_con]
    
    def print_weights(self):
        self.fusion_classifer.print_weights()

#================================================================================================

if __name__ == "__main__":
    #================================================================================================
    device_num = 3
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{device_num}"
    #================================================================================================
    B = 8
    #================================================================================================
    img_mri = torch.randn(B, 1, 128, 128, 128).to('cuda')
    img_pet = torch.randn(B, 1, 128, 128, 128).to('cuda')
    tab_bio = torch.randn(B, 3).to('cuda')
    tab_sca = torch.randn(B, 29).to('cuda')
    mask_mat = torch.ones(B, 4).to('cuda')
    x = (img_mri, img_pet, tab_sca, tab_bio, mask_mat)

    label = torch.randint(0, 2, (B,)) .to('cuda')
    cls_and_rec_criterion = HAD_Loss().to('cuda')
    #================================================================================================
    model = HAD().to('cuda')
    print(f"Model size: {sum(p.numel() for p in model.parameters())*4/1024/1024:.4f} MB")
    
    st = time.time()
    
    for i in range(10):
        y, X, X_rs = model(x)
        loss = cls_and_rec_criterion(y, label, X, X_rs, mask_mat)
        model.zero_grad()
        loss.backward()

    et = time.time()
    print(f"Time: {(et - st)/10:.4f} s")
    print(y.shape)