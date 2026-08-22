import os
import glob
import re
import shutil
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from models import HSIVisualizationModel
from pytorch_metric_learning import losses
from sklearn.model_selection import KFold 

# ================= Configuration =================
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_THIS_DIR)
PATCH_DIR = os.path.join(PROJECT_ROOT, "dataset", "processed")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "outputs")
NUM_BANDS = 5
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K_FOLDS = 5 

# ================= Dataset =================
class PatchDataset(Dataset):
    def __init__(self, file_list):
        self.samples = file_list

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fpath = self.samples[idx]
        patch = np.load(fpath)
        label = 1.0 if os.path.basename(os.path.dirname(fpath)) == '1' else 0.0
        patch_tensor = torch.from_numpy(patch).float().permute(2, 0, 1)
        return patch_tensor, torch.tensor(label).float()


def apply_mixup(imgs, labels, alpha=0.4):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = imgs.size(0)
    index = torch.randperm(batch_size).to(imgs.device)
    mixed_imgs = lam * imgs + (1 - lam) * imgs[index, :]
    labels_a, labels_b = labels, labels[index]
    return mixed_imgs, labels_a, labels_b, lam


# =================K-fold cross-validation =================
def get_kfold_patient_files(patch_dir, k=5):
    """
    Logic:
    1. Scan the folder and extract all unique patient IDs of class 0 and class 1.
    2. Use KFold to divide the patients of both classes separately, ensuring that the data distribution in each fold is balanced.
    3. The yield function returns the train_files and val_files for each fold.
    """

    def get_patient_id(file_path):
        """Extract the leading patient ID from a generated patch filename."""
        stem = os.path.splitext(os.path.basename(file_path))[0]
        source_name = re.sub(r"_y\d+_x\d+$", "", stem)
        match = re.match(r"\s*(\d{8})", source_name)
        return match.group(1) if match else source_name

    def get_files_and_pids(cls_name):
        cls_dir = os.path.join(patch_dir, cls_name)
        files = glob.glob(os.path.join(cls_dir, "*.npy"))
        pids = sorted({get_patient_id(file_path) for file_path in files})
        return files, pids

    files_0, pids_0 = get_files_and_pids('0')
    files_1, pids_1 = get_files_and_pids('1')

    pids_0 = np.array(pids_0)
    pids_1 = np.array(pids_1)

    shared_pids = set(pids_0).intersection(pids_1)
    if shared_pids:
        raise ValueError(
            "The same patient ID appears in both label folders: "
            f"{sorted(shared_pids)}"
        )
    if len(pids_0) < k or len(pids_1) < k:
        raise ValueError(
            f"At least {k} patients are required in each class; found "
            f"class 0={len(pids_0)}, class 1={len(pids_1)}."
        )

    kf = KFold(n_splits=k, shuffle=True, random_state=21)

    splits_0 = list(kf.split(pids_0))
    splits_1 = list(kf.split(pids_1))

    for fold in range(k):
        train_idx_0, val_idx_0 = splits_0[fold]
        train_idx_1, val_idx_1 = splits_1[fold]

        train_pids_0 = pids_0[train_idx_0]
        val_pids_0 = pids_0[val_idx_0]
        train_pids_1 = pids_1[train_idx_1]
        val_pids_1 = pids_1[val_idx_1]

        train_pids = set(train_pids_0).union(set(train_pids_1))
        val_pids = set(val_pids_0).union(set(val_pids_1))

        train_files = [f for f in (files_0 + files_1) if get_patient_id(f) in train_pids]
        val_files = [f for f in (files_0 + files_1) if get_patient_id(f) in val_pids]

        yield fold, train_files, val_files, len(train_pids_0), len(train_pids_1), len(val_pids_0), len(val_pids_1)


# ================= Train and Validation =================

def train():
    kfold_splits = get_kfold_patient_files(PATCH_DIR, k=K_FOLDS)
    fold_results = {}
    best_overall_loss = float("inf")
    best_overall_fold = None
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    final_model_path = os.path.join(CHECKPOINT_DIR, "resnet_best_model.pth")

    for fold, train_files, val_files, t0, t1, v0, v1 in kfold_splits:
        print(f"\n{'=' * 20} Starting Fold {fold + 1}/{K_FOLDS} Training {'=' * 20}")
        print(f"Train set: {t0} patients (class 0) + {t1} patients (class 1), total {len(train_files)} patches")
        print(f"Validation set: {v0} patients (class 0) + {v1} patients (class 1), total {len(val_files)} patches")

        train_class_counts = np.bincount(
            [1 if os.path.basename(os.path.dirname(f)) == '1' else 0 for f in train_files],
            minlength=2
        ).astype(np.float32)
        class_weights = np.array([
            1.0 if count == 0 else (train_class_counts.sum() / (2.0 * count))
            for count in train_class_counts
        ], dtype=np.float32)
        class_weight_tensor = torch.tensor(class_weights, device=DEVICE, dtype=torch.float32)
        print(f"Class weights for this fold: {class_weights.tolist()}")

        train_dataset = PatchDataset(train_files)
        val_dataset = PatchDataset(val_files)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

        train_size = len(train_dataset)
        val_size = len(val_dataset)

        model = HSIVisualizationModel().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LR)
        supervised_contrastive_loss = losses.SupConLoss().to(DEVICE)

        best_val_loss = float('inf')
        # Save one best model for each fold directly in the project directory.
        save_path = os.path.join(
            CHECKPOINT_DIR,
            f"resnet_best_model_fold_{fold + 1}.pth"
        )

        best_acc_this_fold = 0.0

        for epoch in range(EPOCHS):
            # --- Training Phase ---
            model.train()
            train_loss, train_correct = 0.0, 0
            pbar = tqdm(train_loader, desc=f"Fold {fold + 1} - Epoch {epoch + 1}/{EPOCHS} [Train]", leave=False)

            for imgs, labels in pbar:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                sample_weights = class_weight_tensor[labels.long()]
                optimizer.zero_grad()

                if epoch < EPOCHS - 20:
                    mixed_imgs, labels_a, labels_b, lam = apply_mixup(imgs, labels, alpha=0.4)
                    patch_scores, embeddings = model(mixed_imgs, training=True)
                    scores = patch_scores.squeeze()
                    if scores.ndim == 0: scores = scores.unsqueeze(0)

                    sample_weights_a = class_weight_tensor[labels_a.long()]
                    sample_weights_b = class_weight_tensor[labels_b.long()]
                    loss_a = (sample_weights_a * (scores - labels_a).pow(2)).mean()
                    loss_b = (sample_weights_b * (scores - labels_b).pow(2)).mean()
                    loss_mse = lam * loss_a + (1 - lam) * loss_b

                    with torch.no_grad():
                        _, orig_embeddings = model(imgs, training=True)
                    loss_con = supervised_contrastive_loss(orig_embeddings, labels)

                    total_loss = loss_mse + 0.5 * loss_con
                    target_labels = labels_a if lam > 0.5 else labels_b
                else:
                    patch_scores, embeddings = model(imgs, training=True)
                    scores = patch_scores.squeeze()
                    if scores.ndim == 0: scores = scores.unsqueeze(0)

                    loss_mse = (sample_weights * (scores - labels).pow(2)).mean()
                    loss_con = supervised_contrastive_loss(embeddings, labels)
                    total_loss = loss_mse + 0.5 * loss_con
                    target_labels = labels

                total_loss.backward()
                optimizer.step()

                train_loss += total_loss.item() * imgs.size(0)
                train_correct += ((scores > 0.5).float() == target_labels).sum().item()
                pbar.set_postfix({"Loss": f"{total_loss.item():.4f}"})

            # --- Validation Phase ---
            model.eval()
            val_loss, val_correct = 0.0, 0
            with torch.no_grad():
                for imgs, labels in val_loader: 
                    imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                    output = model(imgs, training=False)

                    scores = output[0] if isinstance(output, (tuple, list)) else output
                    scores = scores.squeeze()
                    if scores.ndim == 0: scores = scores.unsqueeze(0)

                    loss_mse_val = F.mse_loss(scores, labels)
                    val_loss += loss_mse_val.item() * imgs.size(0)

                    preds = (scores > 0.5).float()
                    val_correct += (preds == labels).sum().item()

            avg_train_acc = train_correct / max(train_size, 1)
            avg_val_acc = val_correct / max(val_size, 1)
            avg_val_loss = val_loss / max(val_size, 1)

            print(
                f"Fold {fold + 1} - Epoch {epoch + 1}: Train Acc: {avg_train_acc:.2%}, Val Acc: {avg_val_acc:.2%}, Val Loss: {avg_val_loss:.4f}")

            # --- Based on Validation Set Save Logic ---
            if epoch >= EPOCHS - 20:
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    torch.save(model.state_dict(), save_path)
                    print(
                        f"---> [Fold {fold + 1}] Better model found during stable phase (Loss: {best_val_loss:.4f}), saved to: {os.path.basename(save_path)}")
                    best_acc_this_fold = avg_val_acc

        fold_results[f"Fold_{fold + 1}"] = {"Best_Loss": best_val_loss, "Acc": best_acc_this_fold}

        if best_val_loss < best_overall_loss:
            best_overall_loss = best_val_loss
            best_overall_fold = fold + 1
            shutil.copy2(save_path, final_model_path)

    # Print the summary of all 5 folds
    print("\n================= 5-Fold Cross-Validation Summary =================")
    for fold_name, metrics in fold_results.items():
        print(f"{fold_name} -> Best validation Loss: {metrics['Best_Loss']:.4f}, corresponding Acc: {metrics['Acc']:.2%}")

    mean_val_acc = np.mean([metrics["Acc"] for metrics in fold_results.values()])
    print(f"Mean validation accuracy across {K_FOLDS} folds: {mean_val_acc:.2%}")

    print(
        f"Best overall checkpoint: Fold {best_overall_fold} "
        f"(validation loss={best_overall_loss:.4f}) -> {final_model_path}"
    )


if __name__ == "__main__":
    train()
