
"""
reference from:  https://github.com/galtay/hilbertcurve
"""

import torch
from tqdm import tqdm
import os

morton_to_hilbert_table = [
    48, 33, 27, 34, 47, 78, 28, 77,
    66, 29, 51, 52, 65, 30, 72, 63,
    76, 95, 75, 24, 53, 54, 82, 81,
    18,  3, 17, 80, 61,  4, 62, 15,
    0, 59, 71, 60, 49, 50, 86, 85,
    84, 83,  5, 90, 79, 56,  6, 89,
    32, 23,  1, 94, 11, 12,  2, 93,
    42, 41, 13, 14, 35, 88, 36, 31,
    92, 37, 87, 38, 91, 74,  8, 73,
    46, 45,  9, 10,  7, 20, 64, 19,
    70, 25, 39, 16, 69, 26, 44, 43,
    22, 55, 21, 68, 57, 40, 58, 67,
]

hilbert_to_morton_table = [
    48, 33, 35, 26, 30, 79, 77, 44,
    78, 68, 64, 50, 51, 25, 29, 63,
    27, 87, 86, 74, 72, 52, 53, 89,
    83, 18, 16,  1,  5, 60, 62, 15,
    0, 52, 53, 57, 59, 87, 86, 66,
    61, 95, 91, 81, 80,  2,  6, 76,
    32,  2,  6, 12, 13, 95, 91, 17,
    93, 41, 40, 36, 38, 10, 11, 31,
    14, 79, 77, 92, 88, 33, 35, 82,
    70, 10, 11, 23, 21, 41, 40,  4,
    19, 25, 29, 47, 46, 68, 64, 34,
    45, 60, 62, 71, 67, 18, 16, 49,
]

def transform_curve(in_val, bits, lookup_table):
    transform = 0
    out_val = 0
    for i in range(3 * (bits - 1), -1, -3):
        shift = i if i >= 0 else 0
        part = (in_val >> shift) & 0x7
        transform = lookup_table[transform | part]
        out_val = (out_val << 3) | (transform & 0x7)
        transform &= ~0x7
    return out_val

def morton_to_hilbert_3d(morton_index, bits):
    return transform_curve(morton_index, bits, morton_to_hilbert_table)

def hilbert_to_morton_3d(hilbert_index, bits):
    return transform_curve(hilbert_index, bits, hilbert_to_morton_table)

def xyz_to_morton(x, y, z, bits):
    morton = 0
    for i in range(bits):
        morton |= ((x >> i) & 1) << (3*i) | \
                 ((y >> i) & 1) << (3*i+1) | \
                 ((z >> i) & 1) << (3*i+2)
    return morton

def morton_to_xyz(morton, bits):
    x = y = z = 0
    for i in range(bits):
        x |= ((morton >> (3*i)) & 1) << i
        y |= ((morton >> (3*i+2)) & 1) << i
        z |= ((morton >> (3*i+4)) & 1) << i
    return x, y, z

def rotate_and_translate(n, a_xyz, axis, direction='s'):
    """
        Rotate a given 3D array 90° clockwise or counterclockwise around a specified axis, 
        and translate it to ensure it returns to its original position.

        Parameters:
        a_xyz: An array of shape [(2^k)^3, 3], representing the x, y, z coordinates corresponding 
               to the indices of a cube with edge length 2^k.
        axis: The axis of rotation, either 'x', 'y', or 'z'.
        direction: The direction of rotation, 's' (clockwise) or 'n' (counterclockwise).

        Returns:
        The rotated and translated array.
    """
    a_xyz_rotated = a_xyz.clone()

    if axis == 'z':
        if direction == 's':
            x = a_xyz[:, 0]
            y = a_xyz[:, 1]
            a_xyz_rotated[:, 0] = y                   # x' = y
            a_xyz_rotated[:, 1] = (n - 1) - x         # y' = n-1 - x
        elif direction == 'n':
            x = a_xyz[:, 0]
            y = a_xyz[:, 1]
            a_xyz_rotated[:, 0] = (n - 1) - y         # x' = n-1 - y
            a_xyz_rotated[:, 1] = x                   # y' = x

    elif axis == 'x':
        if direction == 's':
            y = a_xyz[:, 1]
            z = a_xyz[:, 2]
            a_xyz_rotated[:, 1] = z                   # y' = z
            a_xyz_rotated[:, 2] = (n - 1) - y         # z' = n-1 - y
        elif direction == 'n':
            y = a_xyz[:, 1]
            z = a_xyz[:, 2]
            a_xyz_rotated[:, 1] = (n - 1) - z         # y' = n-1 - z
            a_xyz_rotated[:, 2] = y                   # z' = y

    elif axis == 'y':
        if direction == 's':
            x = a_xyz[:, 0]
            z = a_xyz[:, 2]
            a_xyz_rotated[:, 0] = (n - 1) - z         # x' = n-1 - z
            a_xyz_rotated[:, 2] = x                   # z' = x
        elif direction == 'n':
            x = a_xyz[:, 0]
            z = a_xyz[:, 2]
            a_xyz_rotated[:, 0] = z                   # x' = z
            a_xyz_rotated[:, 2] = (n - 1) - x         # z' = n-1 - x

    else:
        raise ValueError("Invalid axis")

    return a_xyz_rotated

def convert_coordinates_to_linear(x, D):

    i = x[:, 0]  
    j = x[:, 1]  
    k = x[:, 2]  
  
    linear_indices = i * D**2 + j * D + k 
  
    return linear_indices

def make_3_lines(bits):
    n = 2**bits

    points = []
    for x in range(n):
        for y in range(n):
            for z in range(n):
                morton = xyz_to_morton(x, y, z, bits)
                idx = morton_to_hilbert_3d(morton, bits)
                points.append((idx, x, y, z))
    
    points.sort()

    xyz_1 = torch.tensor(points)[:, 1:] # [(2^k)^3, 3]
    xyz_2 = xyz_1[:, [2, 0, 1]]
    xyz_3 = xyz_1[:, [1, 2, 0]]

    xyz_1_r = rotate_and_translate(n, xyz_1, 'z', 's')
    xyz_1_rr = rotate_and_translate(n, xyz_1_r, 'z', 's')

    xyz_2_r = rotate_and_translate(n, xyz_2, 'y', 's')
    xyz_2_rr = rotate_and_translate(n, xyz_2_r, 'y', 's')

    l1 = convert_coordinates_to_linear(xyz_3, 2 ** bits)
    l2 = convert_coordinates_to_linear(xyz_1_rr, 2 ** bits)
    l3 = convert_coordinates_to_linear(xyz_2_rr, 2 ** bits)

    return l1, l2, l3

def index_reverse(l1, l2, l3):

    l1_inv = torch.zeros_like(l1)
    l2_inv = torch.zeros_like(l2)
    l3_inv = torch.zeros_like(l3)

    for i in range(len(l1)):
        l1_inv[l1[i]] = i
        l2_inv[l2[i]] = i
        l3_inv[l3[i]] = i

    return l1_inv, l2_inv, l3_inv

def generate_index(max_bits=6, index_save_path = 'IndexList'):
    
    print('\nGenerating 3D Hilbert curve index mapping...\n')
    print('This process will create a mapping file in IndexList for fast conversion')

    if not os.path.exists(index_save_path):
        os.makedirs(index_save_path)
    for bits in tqdm(range(1, max_bits + 1)):
        n = 2**bits
        l1, l2, l3 = make_3_lines(bits) 
        l1_inv, l2_inv, l3_inv = index_reverse(l1, l2, l3)
        all_index = torch.stack([l1, l2, l3, l1_inv, l2_inv, l3_inv], dim=0) 
        torch.save(all_index, f'{index_save_path}/Hilbert_d{n}.pth')

if __name__ == '__main__':
    generate_index()