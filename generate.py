# === FULL PIPELINE: GENERATE CONDITIONED VOXELS FROM JSON (NO INPUT DISTRIBUTION) ===

import torch
import numpy as np
from network.model_trainer import DiffusionModel
from utils.utils import ensure_directory
import argparse
import os
import json
import joblib
from tqdm import tqdm
from bitstring import BitArray

# =====================
# DEVICE
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
# =====================
# VOXEL SAVE FUNCTION
# =====================
def save_voxel(voxel, out_path):
    """Threshold and save voxel grid to .voxel file"""
    voxel = (voxel > 0.5).astype(np.float32)
    flat_voxel = voxel.flatten()
    bits_str = np.where(flat_voxel == 1, '0b1', '0b0')
    bits = BitArray(''.join(bits_str))
    reordered_bits = BitArray()
    for i in range(0, len(bits), 8):
        reordered_bits.append(bits[i:i+8][::-1])
    with open(out_path, 'wb') as f:
        reordered_bits.tofile(f)

# =====================
# GENERATION PIPELINE FROM JSON
# =====================
def generate_from_json(model_path, json_path, output_path, num_generate=1, steps=100):
    # Load model
    model = DiffusionModel.load_from_checkpoint(model_path).to(device)
    generator = model.ema_model

    # Load material properties from JSON
    with open(json_path, 'r') as f:
        mat_data = json.load(f)['merged_C']

    C11_all = np.array(mat_data['C11'])
    C12_all = np.array(mat_data['C12'])
    C44_all = np.array(mat_data['C44'])

    # Load scalers
    scaler_E = joblib.load('./scaler_C11')
    scaler_v = joblib.load('./scaler_C12')
    scaler_G = joblib.load('./scaler_C44')

    # Create output dir
    generated_dir = os.path.join(output_path, "generated")
    ensure_directory(generated_dir)

    # Iterate over material entries
    for index in tqdm(range(len(C11_all)), desc="Generating dataset"):
        # Condition tensor from material properties
        E_data = scaler_E.transform(C11_all[index].reshape(1, -1)).reshape(-1)
        v_data = scaler_v.transform(C12_all[index].reshape(1, -1)).reshape(-1)
        G_data = scaler_G.transform(C44_all[index].reshape(1, -1)).reshape(-1)
        
        # Use volume fraction as 0.5 if no initial voxel
        vol_fraction = 0.5
        tensor_c = np.array([E_data[0], G_data[0], v_data[0], vol_fraction], dtype=np.float32)

        # Initialize pure noise (64³)
        noise = torch.randn((num_generate, 1, 64, 64, 64), device=device)

        # Generate voxels
        res_tensor = generator.sample_with_tensor(
            tensor_c=tensor_c, 
            batch_size=num_generate, 
            steps=steps, 
            tensor_w=1.0,
        )

        # Save generated voxels
        for j in range(num_generate):
            gen_voxel = res_tensor[j].squeeze().cpu().numpy()
            save_voxel(gen_voxel, os.path.join(generated_dir, f"generated_{index}_{j}.voxel"))

# =====================
# ENTRY POINT
# =====================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--json_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, default='./outputs')
    parser.add_argument('--num_generate', type=int, default=1)
    parser.add_argument('--steps', type=int, default=100)  # increase for smoother output
    args = parser.parse_args()

    generate_from_json(args.model_path, args.json_path, args.output_path, args.num_generate, args.steps)
