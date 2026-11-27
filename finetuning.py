"""EARLY DRAFT - kept for reference.

First attempt at supervised fine-tuning. Note: Qwen2-VL is not a seq2seq model,
so AutoModelForSeq2SeqLM does not load it. See dpo_finetuning.ipynb for the
later preference-based approach.
"""
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from PIL import Image
from torchvision import transforms
import os

# Load model and tokenizer
model_name = "Qwen/Qwen2-VL-2B"  # Specify the model version you want to fine-tune
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Define image transformations for preprocessing
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Custom Dataset Class
class ImageTextDataset(Dataset):
    def __init__(self, dataset_entries, transform=None, tokenizer=None):
        self.dataset_entries = dataset_entries
        self.transform = transform
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.dataset_entries)

    def __getitem__(self, idx):
        entry = self.dataset_entries[idx]
        image_path = entry['image_path']
        description = entry['description']

        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # Tokenize text description
        inputs = self.tokenizer(description, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
        
        return {
            "image": image,
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze()
        }

# Prepare your data entries here
dataset_entries = [
    # Replace these with your actual file paths and descriptions
    {"image_path": "/path/to/image_1.png", "description": "Description for image 1."},
    {"image_path": "/path/to/image_2.png", "description": "Description for image 2."},
]

# Instantiate Dataset and DataLoader
dataset = ImageTextDataset(dataset_entries, transform=image_transforms, tokenizer=tokenizer)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

# Set up the model and training configurations
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

# Training Loop
epochs = 3
for epoch in range(epochs):
    model.train()
    for batch in dataloader:
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # Forward pass
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=images, labels=input_ids)
        loss = outputs.loss

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch + 1}, Loss: {loss.item()}")

# Save the fine-tuned model for future use
model.save_pretrained("fine_tuned_qwen2_vl_2b")
tokenizer.save_pretrained("fine_tuned_qwen2_vl_2b")
