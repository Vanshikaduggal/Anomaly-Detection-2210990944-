# patchcore_like_memory.py
import os
import glob
import numpy as np
from tqdm import tqdm
import cv2
import torch
import torchvision.transforms as T
import torchvision.models as models
from sklearn.decomposition import IncrementalPCA
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
import pickle

# -------- USER CONFIG --------
NORMAL_FOLDER = r"C:\Projects\anomalib\GAN-Traning Images"   # folder with only healthy (normal) JPGs (or subfolders)
MEMORY_BANK_FILE = r"C:\Projects\anomalib\memory_bank.npz"       # will save features and meta
PCA_FILE = r"C:\Projects\anomalib\ipca.pkl"
USE_FAISS = False                          # set True if you want to use faiss (faster for big banks)
N_PCA_COMPONENTS = 128                     # reduce feature dim to this (tune)
CORESET_SAMPLE_RATIO = 0.05                # fraction to keep from all patch features (tune, e.g. 0.01..0.1)
BATCH_SIZE = 8                             # images per GPU batch when extracting features
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONE_NAME = "wide_resnet50_2"          # or 'resnet18' etc.
LAYER_TO_HOOK = "layer3"                   # which ResNet layer's output to use (feature map)
IMG_SIZE = 512                             # transform size (square). choose to preserve small lesions via tiling if needed
# ------------------------------

# Helpers
def list_images(root):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(root, "**", e), recursive=True)
    return sorted(files)

# Build backbone and hook
def get_backbone(name="wide_resnet50_2", pretrained=True, device="cuda"):
    if name == "wide_resnet50_2":
        backbone = models.wide_resnet50_2(pretrained=pretrained)
    elif name == "resnet18":
        backbone = models.resnet18(pretrained=pretrained)
    else:
        raise ValueError("Backbone not implemented")
    backbone = backbone.to(device).eval()
    return backbone

# Extract feature maps by registering a forward hook on chosen layer
def make_feature_extractor(backbone, layer_name="layer3"):
    fmap = {}
    def hook(module, inp, out):
        fmap['feat'] = out.detach()
    # find submodule
    module = dict(backbone.named_modules())[layer_name]
    module.register_forward_hook(hook)
    return fmap

# Preprocess transforms
def get_transform(img_size=512):
    # For MRI grayscale images: replicate channel if 1-ch
    return T.Compose([
        T.ToPILImage(),
        T.Resize((img_size, img_size)),
        T.ToTensor(),           # [0,1]
        # ImageNet normalization -- if you use MRI, consider mean/std computed on your dataset instead
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

def preprocess_img_cv2(path, img_size):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # keep grayscale if single channel
    if img is None:
        raise RuntimeError(f"Couldn't read {path}")
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)  # replicate grayscale -> 3ch
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    return img

# Extract patch features from image tensor using hooked fmap
@torch.no_grad()
def extract_features_from_image(image_np, backbone, fmap_dict, transform, device="cuda"):
    # image_np: HxWx3 uint8 BGR or RGB (we'll treat as BGR->RGB)
    img_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    x = transform(img_rgb)  # Tensor CxHxW
    x = x.unsqueeze(0).to(device)
    _ = backbone(x)  # forward; hook populates fmap
    feat = fmap_dict['feat'].cpu().squeeze(0)  # C x Hf x Wf
    # reshape to (num_patches, C)
    C, Hf, Wf = feat.shape
    feat = feat.permute(1, 2, 0).reshape(-1, C).numpy()  # (Hf*Wf, C)
    return feat, (Hf, Wf), img_rgb.shape[:2]  # patch features, fmap shape, original image HxW

# Build memory bank from normals: incremental PCA + coreset sampling
def build_memory_bank(normal_paths, backbone, fmap_dict, transform, device="cuda",
                      ipca_components=128, batch_size=8, coreset_ratio=0.05):
    # 1) First pass: compute IncrementalPCA fit to reduce dimension (fit on patches in chunks)
    ipca = IncrementalPCA(n_components=ipca_components)
    n_files = len(normal_paths)
    print("Fitting IncrementalPCA on patch features (may take some time)...")
    # stream extraction
    accumulated = 0
    for i in tqdm(range(0, n_files, batch_size)):
        batch_paths = normal_paths[i:i+batch_size]
        feats_batch = []
        for p in batch_paths:
            img = preprocess_img_cv2(p, IMG_SIZE)
            f, _, _ = extract_features_from_image(img, backbone, fmap_dict, transform, device)
            feats_batch.append(f)
        feats_batch = np.vstack(feats_batch)  # (num_patches_total, C)
        ipca.partial_fit(feats_batch)
        accumulated += feats_batch.shape[0]
    print(f"IPCA fitted on ~{accumulated} patches")

    # 2) Second pass: transform and gather all features (but sample a coreset if huge)
    all_features = []
    for i in tqdm(range(0, n_files, batch_size)):
        batch_paths = normal_paths[i:i+batch_size]
        for p in batch_paths:
            img = preprocess_img_cv2(p, IMG_SIZE)
            f, _, _ = extract_features_from_image(img, backbone, fmap_dict, transform, device)
            f_reduced = ipca.transform(f)  # (num_patches, comp)
            all_features.append(f_reduced)
    all_features = np.vstack(all_features)  # (total_patches, comp)
    print("Total patch features:", all_features.shape)

    # 3) Coreset sampling (random subset for simplicity)
    n_keep = max(1000, int(all_features.shape[0] * coreset_ratio))  # at least 1000
    print(f"Sampling coreset: keeping {n_keep} / {all_features.shape[0]}")
    idx = np.random.choice(all_features.shape[0], n_keep, replace=False)
    memory_bank = all_features[idx]

    return memory_bank, ipca

# Build NN index (sklearn)
def build_nn_index(memory_bank):
    nn = NearestNeighbors(n_neighbors=1, algorithm='auto', metric='euclidean')
    nn.fit(memory_bank)
    return nn

# Score a query image
def score_image(image_path, backbone, fmap_dict, transform, nn_index, ipca, device="cuda"):
    img = preprocess_img_cv2(image_path, IMG_SIZE)
    feats, (Hf, Wf), (Horig, Worig) = extract_features_from_image(img, backbone, fmap_dict, transform, device)
    feats_reduced = ipca.transform(feats)  # (num_patches, comp)
    # compute nearest neighbor distance to memory bank for each patch
    dists, _ = nn_index.kneighbors(feats_reduced, return_distance=True)  # shape (num_patches,1)
    dists = dists.squeeze(1)  # (num_patches,)
    # make heatmap: reshape to Hf x Wf then resize to orig image size
    heatmap = dists.reshape(Hf, Wf)
    heatmap_resized = cv2.resize(heatmap, (Worig, Horig), interpolation=cv2.INTER_CUBIC)
    # image anomaly score: aggregate (max or mean). PatchCore uses max pooling
    image_score = float(np.max(heatmap))
    return heatmap_resized, image_score, img

# visualization
def show_heatmap_overlay(img_rgb, heatmap, alpha=0.5, cmap='jet'):
    plt.figure(figsize=(8,8))
    plt.imshow(img_rgb)
    plt.imshow(heatmap, cmap=cmap, alpha=alpha)
    plt.axis('off')
    plt.show()

# ---------- Main usage ----------
if __name__ == "__main__":
    torch.set_grad_enabled(False)
    # find images
    normal_paths = list_images(NORMAL_FOLDER)
    print("Found normal images:", len(normal_paths))
    transform = get_transform(IMG_SIZE)

    # backbone + hook
    backbone = get_backbone(BACKBONE_NAME, pretrained=True, device=DEVICE)
    fmap_dict = make_feature_extractor(backbone, LAYER_TO_HOOK)

    # If memory bank already saved, load it
    if os.path.exists(MEMORY_BANK_FILE) and os.path.exists(PCA_FILE):
        print("Loading memory bank and PCA...")
        mem = np.load(MEMORY_BANK_FILE)
        memory_bank = mem["arr_0"]
        with open(PCA_FILE, "rb") as f:
            ipca = pickle.load(f)
        nn_index = build_nn_index(memory_bank)
    else:
        memory_bank, ipca = build_memory_bank(normal_paths, backbone, fmap_dict, transform, DEVICE,
                                              ipca_components=N_PCA_COMPONENTS, batch_size=BATCH_SIZE,
                                              coreset_ratio=CORESET_SAMPLE_RATIO)
        np.savez_compressed(MEMORY_BANK_FILE, memory_bank)
        with open(PCA_FILE, "wb") as f:
            pickle.dump(ipca, f)
        nn_index = build_nn_index(memory_bank)
        print("Memory bank saved.")

    # Example: score single query image
    # QUERY_IMAGE = r"C:\Projects\anomalib\GAN-Traning Images\OAS2_0002_MR1_y_slice_132.jpg"
    QUERY_IMAGE = r"C:\Projects\anomalib\image.png"
    heatmap, score, img = score_image(QUERY_IMAGE, backbone, fmap_dict, transform, nn_index, ipca, DEVICE)
    print("Image score (max patch dist):", score)
    show_heatmap_overlay(img, (heatmap - heatmap.min()) / (heatmap.ptp() + 1e-8))

