"""
Data Pipeline for ImageCLEFmed Caption 2026
============================================
Reads captions.csv, splits train/valid by ID prefix,
and creates a PyTorch Dataset that formats data for LLaVA-OneVision.

Usage:
    from data_pipeline import get_datasets
    train_dataset, valid_dataset = get_datasets(
        dataset_dir="/work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/dev_caption"
    )
"""

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


# The prompt we give to every image — this is what the "user" asks the model.
# The model's job is to generate the caption as the "assistant" response.
# We use a consistent prompt so the model learns the task uniformly.
CAPTION_PROMPT = "Describe this medical image."


class MedCaptionDataset(Dataset):
    """
    PyTorch Dataset for medical image captioning.

    Why a custom Dataset?
    - We have 116K+ images — can't load all into RAM at once
    - Dataset.__getitem__ loads ONE image at a time, on-demand
    - PyTorch's DataLoader then batches and parallelizes this

    Each sample returns:
    - image: a PIL Image object (not a tensor — the processor handles conversion)
    - conversation: the chat-format that LLaVA expects
    """

    def __init__(self, dataframe, image_dir):
        """
        Args:
            dataframe: pandas DataFrame with columns ['ID', 'Caption']
            image_dir: path to the folder containing .jpg images
        """
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = image_dir

    def __len__(self):
        """How many samples in this dataset — DataLoader needs this."""
        return len(self.df)

    def __getitem__(self, idx):
        """
        Load one sample by index.

        This is called by DataLoader like: dataset[0], dataset[1], etc.
        It loads the image from disk and formats the conversation.
        """
        row = self.df.iloc[idx]
        image_id = row["ID"]
        caption = row["Caption"]

        # Build the image file path: ID + .jpg
        image_path = os.path.join(self.image_dir, f"{image_id}.jpg")
        image = Image.open(image_path).convert("RGB")

        # Format as LLaVA conversation
        # "user" provides the image + prompt
        # "assistant" provides the caption (this is what the model learns to generate)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": CAPTION_PROMPT},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": caption},
                ],
            },
        ]

        return {
            "image": image,
            "conversation": conversation,
        }


def get_datasets(dataset_dir):
    """
    Main entry point — reads CSV, splits train/valid, returns two Datasets.

    How the split works:
    - IDs containing '_train_' go to training set
    - IDs containing '_valid_' go to validation set
    - No random splitting needed — ImageCLEF already defined the split via ID naming

    Args:
        dataset_dir: path to extracted dataset folder (e.g., .../dev_caption)
                     must contain captions.csv and images/ subfolder

    Returns:
        (train_dataset, valid_dataset) — both are MedCaptionDataset instances
    """
    csv_path = os.path.join(dataset_dir, "captions.csv")
    image_dir = os.path.join(dataset_dir, "images")

    # Read the CSV
    df = pd.read_csv(csv_path)
    print(f"Total samples: {len(df)}")

    # Split by ID prefix
    train_mask = df["ID"].str.contains("_train_")
    valid_mask = df["ID"].str.contains("_valid_")

    train_df = df[train_mask]
    valid_df = df[valid_mask]
    print(f"Train: {len(train_df)} | Valid: {len(valid_df)}")

    # Create Dataset objects
    train_dataset = MedCaptionDataset(train_df, image_dir)
    valid_dataset = MedCaptionDataset(valid_df, image_dir)

    return train_dataset, valid_dataset


# Quick test — run this file directly to verify everything works
if __name__ == "__main__":
    dataset_dir = "/work/nvme/bfxe/mhoque/datasets/ImageCLEFmed_2026/dev_caption"

    train_ds, valid_ds = get_datasets(dataset_dir)

    # Load one sample to verify
    sample = train_ds[0]
    print(f"\nSample image size: {sample['image'].size}")
    print(f"Conversation:\n{sample['conversation']}")
