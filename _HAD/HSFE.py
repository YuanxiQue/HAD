# =================================================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import time
from pytorch_wavelets import DWTForward
'''
python FeaNet/HM3D.py
'''
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# =================================================================================================
try:
    from .mamba import Mamba
    from ._index_maker import generate_index
except:
    from mamba import Mamba
    from _HAD._index_maker import generate_index
# =================================================================================================

""" 3D ResNet Bottleneck Block """

def conv1x1x1(in_planes, out_planes, stride=1):
    """1x1x1 convolution"""
    return nn.Conv3d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

def conv3x3x3(in_planes, out_planes, stride=1):
    """3x3x3 convolution with padding"""
    return nn.Conv3d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

class ResBottleneck(nn.Module):

    expansion = 4

    def __init__(self, in_C, out_C, stride=1):
        super().__init__()
        self.conv1 = conv1x1x1(in_C, out_C)
        self.bn1 = nn.InstanceNorm3d(out_C)
        self.conv2 = conv3x3x3(out_C, out_C, stride=stride)
        self.bn2 = nn.InstanceNorm3d(out_C)
        self.conv3 = conv1x1x1(out_C, out_C * self.expansion)
        self.bn3 = nn.InstanceNorm3d(out_C * self.expansion)

        self.leaky_relu = nn.LeakyReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_C != out_C * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_C, out_C * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_C * self.expansion)
            )

    def forward(self, x):
        
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.leaky_relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.leaky_relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.leaky_relu(out)

        return out

class ResBlock(nn.Module):
     
    def __init__(self, C = 64, layers = [1, 1, 1, 1]):
        super().__init__()
        
        self.in_channels = C
        self.resblock_list = nn.Sequential()
        for block_num in layers:
            self.resblock_list.append(
                self.make_Bottleneck(ResBottleneck, C, block_num, stride=2)
            )
            C *= 2

    def make_Bottleneck(self,block, channels, blocks, stride=1):
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, channels, stride))
            self.in_channels = channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.resblock_list(x)
        return x

# =================================================================================================

""" Stem Block """

class Stem_HSFE(nn.Module):

    def __init__(self, C = 8):
        super().__init__()
        self.conv1 = nn.Conv3d(1, C, kernel_size=3, 
                stride=1, 
                padding=1,
                bias=False
        )
        self.bn = nn.InstanceNorm3d(C)
        self.leaky_relu = nn.LeakyReLU(inplace=True)

        self.maxpool = nn.MaxPool3d(kernel_size=2, stride=2, padding=0)

    def forward(self, x):
        # [B,1,D,H,W] -> [B,C,D/2,H/2,W/2]
        x = self.conv1(x)
        x = self.bn(x)
        x = self.leaky_relu(x)
        x = self.maxpool(x)
        return x

# =================================================================================================

""" HMamba Utility """

def to_seq(tensor_xyz, to_morton_indices):
    # (..., D, D, D) -> (..., D^3)
    flattened = tensor_xyz.flatten(start_dim=-3, end_dim=-1)
    seq1d = flattened.index_select(dim=-1, index=to_morton_indices)
    return seq1d.reshape(*tensor_xyz.shape[:-3], -1)  # : (..., D^3)

def to_xyz(tensor_morton, to_xyz_indices):
    # (..., D^3) -> (..., D, D, D)
    D = round(tensor_morton.shape[-1] ** (1/3))
    assert D**3 == tensor_morton.shape[-1], f"Error Dim"
    flattened = tensor_morton.flatten(start_dim=-1, end_dim=-1)  # (..., D³)
    restored_flat = flattened.index_select(
        dim=-1, # Flatten the 3D index table into 1D
        index=to_xyz_indices.view(-1)  
    )
    return restored_flat.reshape(*tensor_morton.shape[:-1], D, D, D)

def patch_div(x, k):
    # (B, C, D, H, W) -> (B, C * k^3, D // k, H // k, W // k)
    B, C = x.shape[:2]
    D, H, W = x.shape[2:]
    x = x.unfold(2, k, k).unfold(3, k, k).unfold(4, k, k)
    x = x.reshape(B, C * (k ** 3), D // k, H // k, W // k)
    return x

def get_IndexList(n, index_path = 'IndexList'):
    try:
        all_index = torch.load(f"{index_path}/Hilbert_d{n}.pth", weights_only=True)
    except:
        generate_index(index_save_path = index_path) # generate index
        all_index = torch.load(f"{index_path}/Hilbert_d{n}.pth", weights_only=True)
    return all_index

# =================================================================================================
""" HMamba Block """

class HMamba_3S(nn.Module):

    def __init__(self, C, n):
        super().__init__()
        self.all_index = get_IndexList(n)
        self.register_buffer("to_seq_indices", self.all_index[0:3]) 
        self.register_buffer("to_xyz_indices", self.all_index[3:6])
        self.Mamba_List = nn.ModuleList(
            [Mamba(C, d_state = 16, d_conv = 4) for _ in range(3)]
        )
        self.get_weights = nn.Sequential(
            nn.Conv3d(3 * C, C,
                kernel_size=1, stride=1, 
                padding=0, groups=C, bias=False
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):
        ft_list = []
        for i in range(3):
            seq = to_seq(x, self.to_seq_indices[i]) # [B, C, S]
            seq = self.Mamba_List[i](seq.permute(0, 2, 1)).permute(0, 2, 1)
            # reshape
            ft = to_xyz(seq, self.to_xyz_indices[i])
            ft_list.append(ft)

        ft_all_cat = torch.cat(ft_list, dim=1) # [B, 3C, D, D, D]
        CA_weights = self.get_weights(ft_all_cat)
        x = CA_weights * ( ft_list[0] + ft_list[1] + ft_list[2] )
        return x

class HMamba_3S_noneCA(nn.Module):

    def __init__(self, C, n):
        super().__init__()
        self.all_index = get_IndexList(n)
        self.register_buffer("to_seq_indices", self.all_index[0:3])  
        self.register_buffer("to_xyz_indices", self.all_index[3:6])

        self.Mamba_List = nn.ModuleList(
            [Mamba(C, d_state = 16, d_conv = 4) for _ in range(3)]
        )

    def forward(self, x):
        
        ft_list = [] 
      
        for i in range(3):

            seq = to_seq(x, self.to_seq_indices[i])  # [B, C, S]
          
            seq = rearrange(seq, "b c s -> b s c")  # [B, S, C]
            seq = self.Mamba_List[i](seq)            
            seq = rearrange(seq, "b s c -> b c s")   # [B, C, S]
          
            ft = to_xyz(seq, self.to_xyz_indices[i])  # [B, C, D, D, D]
            ft_list.append(ft)

        # no CA
        x = (ft_list[0] + ft_list[1] + ft_list[2]) 

        return x

class Mamba_VM3D_3s(nn.Module):
    
    def __init__(self, C, n):
        super().__init__()
        self.mamba_v1 = Mamba(C, d_state = 16, d_conv = 4)
        self.mamba_v2 = Mamba(C, d_state = 16, d_conv = 4)
        self.mamba_v3 = Mamba(C, d_state = 16, d_conv = 4)

    def forward(self, x):
        B, C, D, H, W = x.shape

        x_view1 = x
        x_view2 = x.permute(0, 1, 3, 4, 2)
        x_view3 = x.permute(0, 1, 4, 2, 3)

        x_view1 = x_view1.reshape(B, C, -1)  # [B, C, D*H*W]
        x_view2 = x_view2.reshape(B, C, -1)  # [B, C, H*W*D]
        x_view3 = x_view3.reshape(B, C, -1)  # [B, C, W*D*H]

        x_view1 = self.mamba_v1(x_view1.permute(0, 2, 1)).permute(0, 2, 1)
        x_view2 = self.mamba_v2(x_view2.permute(0, 2, 1)).permute(0, 2, 1)
        x_view3 = self.mamba_v3(x_view3.permute(0, 2, 1)).permute(0, 2, 1)    

        x_view1 = x_view1.reshape(B, C, D, H, W)
        x_view2 = x_view2.reshape(B, C, H, W, D)
        x_view3 = x_view3.reshape(B, C, W, D, H)

        x_view2 = x_view2.permute(0, 1, 4, 2, 3)
        x_view3 = x_view3.permute(0, 1, 2, 4, 3)

        x = x_view1 + x_view2 + x_view3

        return x

class Mamba_VM3D_6s(nn.Module):
    
    def __init__(self, C, n):
        super().__init__()
        self.mamba_v1 = Mamba(C, d_state = 16, d_conv = 4)
        self.mamba_v2 = Mamba(C, d_state = 16, d_conv = 4)
        self.mamba_v3 = Mamba(C, d_state = 16, d_conv = 4)

        self.mamba_v1_f = Mamba(C, d_state = 16, d_conv = 4)
        self.mamba_v2_f = Mamba(C, d_state = 16, d_conv = 4)
        self.mamba_v3_f = Mamba(C, d_state = 16, d_conv = 4)

    def forward(self, x):
        B, C, D, H, W = x.shape

        x_view1 = x
        x_view2 = x.permute(0, 1, 3, 4, 2)
        x_view3 = x.permute(0, 1, 4, 2, 3)

        x_view1 = x_view1.reshape(B, C, -1)  # [B, C, D*H*W]
        x_view2 = x_view2.reshape(B, C, -1)  # [B, C, H*W*D]
        x_view3 = x_view3.reshape(B, C, -1)  # [B, C, W*D*H]

        x_view1_f = x_view1.flip(dims=[2])
        x_view2_f = x_view2.flip(dims=[2])
        x_view3_f = x_view3.flip(dims=[2])

        x_view1 = self.mamba_v1(x_view1.permute(0, 2, 1)).permute(0, 2, 1)
        x_view2 = self.mamba_v2(x_view2.permute(0, 2, 1)).permute(0, 2, 1)
        x_view3 = self.mamba_v3(x_view3.permute(0, 2, 1)).permute(0, 2, 1)    

        x_view1_f = self.mamba_v1_f(x_view1_f.permute(0, 2, 1)).permute(0, 2, 1)
        x_view2_f = self.mamba_v2_f(x_view2_f.permute(0, 2, 1)).permute(0, 2, 1)
        x_view3_f = self.mamba_v3_f(x_view3_f.permute(0, 2, 1)).permute(0, 2, 1)

        x_view1_f = x_view1_f.flip(dims=[2])
        x_view2_f = x_view2_f.flip(dims=[2])
        x_view3_f = x_view3_f.flip(dims=[2])

        x_view1 = x_view1.reshape(B, C, D, H, W)
        x_view2 = x_view2.reshape(B, C, H, W, D)
        x_view3 = x_view3.reshape(B, C, W, D, H)

        x_view1_f = x_view1_f.reshape(B, C, D, H, W)
        x_view2_f = x_view2_f.reshape(B, C, H, W, D)
        x_view3_f = x_view3_f.reshape(B, C, W, D, H)

        x_view2 = x_view2.permute(0, 1, 4, 2, 3)
        x_view3 = x_view3.permute(0, 1, 2, 4, 3)
        x_view2_f = x_view2_f.permute(0, 1, 4, 2, 3)
        x_view3_f = x_view3_f.permute(0, 1, 2, 4, 3)

        x = x_view1 + x_view2 + x_view3 + x_view1_f + x_view2_f + x_view3_f

        return x

class Mamba_ToM(nn.Module):
    '''
    From SegMamba: https://github.com/ge-xing/SegMamba
    Xing Z, Ye T, Yang Y, et al. Segmamba: Long-range sequential modeling mamba for 3d medical image segmentation[C]//
    International Conference on Medical Image Computing and Computer-Assisted Intervention. 
    Cham: Springer Nature Switzerland, 2024: 578-588.
    '''

    def __init__(self, C, n_slices):
        super().__init__()
        self.C = C
        self.n_slices = n_slices
      
        self.mamba = Mamba(C)          # Forward direction 
        self.mamba_r = Mamba(C)        # Reverse direction 
        self.mamba_sc = Mamba(C)       # Inter-slice direction 
          
    def forward(self, x):

        B, C, D, H, W = x.shape
          
        # --- Forward direction (D→H→W order) ---
        x_forward = rearrange(x, "b c d h w -> b (d h w) c")  # Flatten into sequence 
        x_forward = self.mamba(x_forward)
        x_forward = rearrange(x_forward, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        # --- Reverse direction (inverse D order) ---
        x_reverse = rearrange(x, "b c d h w -> b (d h w) c")
        x_reverse = torch.flip(x_reverse, dims=[1])          # Flip sequence
        x_reverse = self.mamba_r(x_reverse)
        x_reverse = rearrange(x_reverse, "b (d h w) c -> b c d h w", d=D, h=H, w=W)
        x_reverse = torch.flip(x_reverse, dims=[2])         # Restore D dimension order 

        # --- Inter-slice direction (scan along H dimension) ---
        assert H % self.n_slices == 0, f"H({H}) must be divisible by n_slices({self.n_slices})"  # Ensure divisibility
        H_part = H // self.n_slices
          
        # Split H dimension into n_slices slices, flatten into sequence 
        x_level = rearrange(
            x, 
            "b c d (h_part sh) w -> b (sh d w h_part) c", 
            sh=self.n_slices  # Explicitly specify the number of slices 
        )
        x_level = self.mamba_sc(x_level)  # Process sequence with Mamba
          
        # Restore original shape 
        x_level = rearrange(
            x_level, 
            "b (sh d w h_part) c -> b c d (sh h_part) w", 
            sh=self.n_slices, 
            d=D, 
            h_part=H_part
        )
        x_level = x_level.contiguous().view(B, C, D, H, W)  # Ensure exact shape match 

        # --- Feature fusion and normalization ---
        x_out = x_forward + x_reverse + x_level  # Feature fusion
        return x_out

class HMamba_Bi3S_6s(nn.Module):
    
    def __init__(self, C, n):
        super().__init__()
        self.all_index = get_IndexList(n)
        self.register_buffer("to_seq_indices", self.all_index[0:3])  
        self.register_buffer("to_xyz_indices", self.all_index[3:6])

        self.Mamba_List = nn.ModuleList(
            [Mamba(C, d_state = 16, d_conv = 4) for _ in range(3)]
        )
        self.Mamba_List_flip = nn.ModuleList(
            [Mamba(C, d_state = 16, d_conv = 4) for _ in range(3)]
        )

        self.get_weights = nn.Sequential(
            nn.Conv3d(6 * C, C,
                kernel_size=1, stride=1, 
                padding=0, groups=C, bias=False
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):
        
        ft_list = [] # ft_list：[B, 6, C, D, D, D]
        for i in range(3):
            
            seq0 = to_seq(x, self.to_seq_indices[i]) # [B, C, S]

            seq = self.Mamba_List[i](seq0.permute(0, 2, 1)).permute(0, 2, 1)
            ft = to_xyz(seq, self.to_xyz_indices[i])
            ft_list.append(ft)

            seq_flipped = torch.flip(seq0, dims=[2])
            seq_flipped = self.Mamba_List_flip[i](seq_flipped.permute(0, 2, 1)).permute(0, 2, 1)
            seq_recon = torch.flip(seq_flipped, dims=[2])
            x_flipped = to_xyz(seq_recon, self.to_xyz_indices[i])

            ft_list.append(x_flipped)

        ft_all_cat = torch.cat(ft_list, dim=1) # [B, 6C, D, D, D]
        SA_weights = self.get_weights(ft_all_cat)
        res = SA_weights * ( ft_list[0] + ft_list[1] + ft_list[2] + ft_list[3] + ft_list[4] + ft_list[5] )

        return res

MambaBlock = HMamba_3S

# =================================================================================================

# Default C = 8

class HSFE_1Path_C8(nn.Module): 
    
    def __init__(self, stem_C = 16, hide_dim = 512, is_Feature = False, MambaBlock = 'HMamba_3S'):
        super().__init__()

        self.is_Feature = is_Feature
        self.C = stem_C
        self.stem = Stem_HSFE(C = stem_C)

        if MambaBlock == 'HMamba_3S':
            self.hm = HMamba_3S(self.C, 64)
        elif MambaBlock == 'HMamba_3S_noneCA':
            self.hm = HMamba_3S_noneCA(self.C, 64)
        elif MambaBlock == 'Mamba_VM3D_3s':
            self.hm = Mamba_VM3D_3s(self.C, 64)
        elif MambaBlock == 'Mamba_VM3D_6s':
            self.hm = Mamba_VM3D_6s(self.C, 64)
        elif MambaBlock == 'Mamba_ToM':
            self.hm = Mamba_ToM(self.C, 4)
        elif MambaBlock == 'HMamba_Bi3S_6s':
            self.hm = HMamba_Bi3S_6s(self.C, 64)
        else:
            raise ValueError(f"Unknown MambaBlock: {MambaBlock}")

        self.rb = ResBlock(self.C, [1, 1, 1, 1, 1])
        self.fc = nn.Sequential(
            nn.GELU(),
            nn.Linear(hide_dim * 4, 2),
        )
        self.proj = nn.Sequential(
            nn.Linear(8 * 16 * (64), hide_dim * 4),
        )
    
    def forward(self, x):

        x = self.stem(x)  # (16, 64)
        x = self.hm(x) # (16, 64)
        x = self.rb(x) # (16 * 64, 2)
        x = x.view(x.size(0), -1) # (B, 16 * 64 * 8)
        ft = self.proj(x)
        
        if self.is_Feature:
            return ft
        else:
            x = self.fc(ft)
            return x, ft
        
class HSFE_4Path_C8(nn.Module):

    def __init__(self, stem_C = 8, hide_dim = 1024, is_Feature = False, MambaBlock = 'HMamba_3S'):
        super().__init__()
        self.is_Feature = is_Feature
        self.C = stem_C
        self.stem = Stem_HSFE(C = self.C)
        # ============================================================================
        if MambaBlock == 'HMamba_3S':
            MB = HMamba_3S
        elif MambaBlock == 'HMamba_3S_noneCA':
            MB = HMamba_3S_noneCA
        elif MambaBlock == 'Mamba_VM3D_3s':
            MB = Mamba_VM3D_3s
        elif MambaBlock == 'Mamba_VM3D_6s':
            MB = Mamba_VM3D_6s
        elif MambaBlock == 'Mamba_ToM':
            MB = Mamba_ToM
        elif MambaBlock == 'HMamba_Bi3S_6s':
            MB = HMamba_Bi3S_6s
        else:
            raise ValueError(f"Unknown MambaBlock: {MambaBlock}")
        # ============================================================================
        self.hm_0 = MB(1 * self.C, 64)
        self.hm_1 = MB(2 * self.C, 32)
        self.hm_2 = MB(4 * self.C, 16)     
        self.hm_3 = MB(8 * self.C, 8)
        # ============================================================================

        self.ds_pool_1 = nn.Sequential(
            nn.Conv3d(self.C, 2 * self.C, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(2 * self.C),
            nn.LeakyReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        self.ds_pool_2 = nn.Sequential(
            nn.Conv3d(2 * self.C, 4 * self.C, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(4 * self.C),
            nn.LeakyReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        self.ds_pool_3 = nn.Sequential(
            nn.Conv3d(4 * self.C, 8 * self.C, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(8 * self.C),
            nn.LeakyReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )

        self.rb_0 = ResBlock(1 * self.C, [1, 1, 1, 1, 1])
        self.rb_1 = ResBlock(2 * self.C, [1, 1, 1, 1])
        self.rb_2 = ResBlock(4 * self.C, [1, 1, 1])
        self.rb_3 = ResBlock(8 * self.C, [1, 1])

        self.AptPool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            # nn.LayerNorm(hide_dim),
            nn.Linear(hide_dim, 2),
        )
        self.proj = nn.Sequential(

            nn.Linear(2048 * self.C, hide_dim), 
        )
    
    def forward(self, x):

        x0 = self.stem(x) # (1 * C, 64)
        x1 = self.ds_pool_1(x0) # (2 * C, 32)
        x2 = self.ds_pool_2(x1) # (4 * C, 16)
        x3 = self.ds_pool_3(x2) # (8 * C,  8)

        x0 = self.hm_0(x0) # (1 * C, 64)
        x1 = self.hm_1(x1) # (2 * C, 32)
        x2 = self.hm_2(x2) # (4 * C, 16)
        x3 = self.hm_3(x3) # (8 * C,  8)

        x0 = self.rb_0(x0) # (1 * C * 32 * 2, 2) # (32*C, 2)
        x1 = self.rb_1(x1) # (2 * C * 16 * 2, 2) # (32*C, 2)
        x2 = self.rb_2(x2) # (4 * C *  8 * 2, 2) # (32*C, 2)
        x3 = self.rb_3(x3) # (8 * C *  4 * 2, 2) # (32*C, 2)

        x = torch.cat([x0, x1, x2, x3], dim=1)  # (4 * 64 * C, 2, 2, 2)
        x = x.view(x.size(0), -1) # (B, 128 * C * 8)

        if self.is_Feature:
            ft = self.proj(x)
            return ft
        else:
            ft = self.proj(x)
            x = self.fc(ft)
            return x, ft

# =================================================================================================

def get_HSFE_Net(hide_dim, Ctype='4Path', Mtype='HMamba_3S'):
    if Ctype == '1Path':
        return HSFE_1Path_C8(MambaBlock = Mtype, hide_dim = hide_dim, is_Feature=True)
    elif Ctype == '4Path':
        return HSFE_4Path_C8(MambaBlock = Mtype, hide_dim = hide_dim, is_Feature=True)

HSFE_Net = HSFE_4Path_C8

# =================================================================================================
if __name__ == '__main__':
    import os
    os.chdir("..")
    # =================================================================================================
    device_index = 5
    # =================================================================================================
    batchsize = 8
    input_tensor = torch.randn(batchsize, 1, 128, 128, 128).to(f'cuda:{device_index}')
    model = HSFE_Net().to(f'cuda:{device_index}')
    print(f"Model size: {sum(p.numel() for p in model.parameters())*4/1024/1024:.4f} MB")
    target = torch.randint(0, 2, (batchsize,)).to(f'cuda:{device_index}')
    criterion = nn.CrossEntropyLoss().to(f'cuda:{device_index}')
    st = time.time()
    for i in range(10):
        output = model(input_tensor) # (B, 2)
        loss = criterion(output, target)
        model.zero_grad()
        loss.backward()
    et = time.time()
    print(f"Time: {(et - st)/10:.4f} s")
    print(output.shape)
# =================================================================================================
