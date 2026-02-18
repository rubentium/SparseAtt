import json
import os
import torch
from pathlib import Path
import numpy as np
from datasets import load_from_disk
from torch.utils.data import Dataset

class TextDataset(Dataset):
    """Simple text dataset for language model training."""
    
    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_seq_length: int = 512,
        dataset_idx: int = -1,
        immune_to_masking: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.dataset_idx = dataset_idx
        self.immune_to_masking = immune_to_masking
        self.examples = []
        
        # Load data
        if data_path.endswith(".jsonl"):
            self._load_jsonl(data_path)
        else:
            # Assume it's a directory with HF dataset
            self._load_hf_dataset(data_path)
    
    def _load_jsonl(self, path: str):

        with open(path, "r") as f:
            for line in f:
                data = json.loads(line)
                text = data.get("text", data.get("content", ""))
                if text.strip():
                    self.examples.append(text)
    
    def _load_hf_dataset(self, path: str):
        
        dataset = load_from_disk(path)
        for example in dataset:
            text = example.get("text", example.get("content", ""))
            if text.strip():
                self.examples.append(text)
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        text = self.examples[idx]
        
        # Tokenize
        encodings = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )
        
        input_ids = encodings["input_ids"].squeeze(0)
        attention_mask = encodings["attention_mask"].squeeze(0)
        
        # Labels are same as input_ids for causal LM
        labels = input_ids.clone()
        # Mask padding tokens in labels
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "dataset_idx": self.dataset_idx,
            "immune_to_masking": self.immune_to_masking,
        }


class PreTokenizedDataset(Dataset):
    """Dataset for pre-tokenized data (no tokenization at runtime)."""
    
    def __init__(self, data_path: str, max_seq_length: int = 2048, split_long_sequences: bool = True, dataset_idx: int = -1, immune_to_masking: bool = False):
        """
        Load pre-tokenized data.
        
        Args:
            data_path: Path to directory containing tokenized_data.pt or
                      path to HuggingFace dataset directory with tokenized data
            max_seq_length: Maximum sequence length for each chunk
            split_long_sequences: If True, split sequences longer than max_seq_length into chunks
            dataset_idx: Index of this dataset in mixed dataset configuration
            immune_to_masking: If True, tokens from this dataset are immune to gradient masking
        """
        self.data_path = data_path
        self.max_seq_length = max_seq_length
        self.split_long_sequences = split_long_sequences
        self.dataset_idx = dataset_idx
        self.immune_to_masking = immune_to_masking
        
        # Check if it's a .pt file or directory
        if os.path.isfile(data_path) and data_path.endswith(".pt"):
            # Load from .pt file
            print(f"Loading pre-tokenized data from {data_path}...")
            raw_data = torch.load(data_path)
            self.is_hf_dataset = False
        elif os.path.isdir(data_path):
            # Check for tokenized_data.pt in directory
            pt_path = os.path.join(data_path, "tokenized_data.pt")
            if os.path.exists(pt_path):
                print(f"Loading pre-tokenized data from {pt_path}...")
                raw_data = torch.load(pt_path)
                self.is_hf_dataset = False
            else:
                # Try loading as HuggingFace dataset
                print(f"Loading pre-tokenized HF dataset from {data_path}...")
                raw_data = load_from_disk(data_path)
                self.is_hf_dataset = True
        else:
            raise ValueError(f"Invalid data path: {data_path}")
        
        # Process data: split long sequences if requested
        if self.split_long_sequences:
            print(f"Splitting sequences longer than {max_seq_length} tokens...")
            self.data = raw_data.map(
                        self._split_batch,
                        batched=True,
                        batch_size=1000,       # How many rows to send to one CPU core at once
                        num_proc=len(os.sched_getaffinity(0)),   # Number of available CPU workers
                        remove_columns=raw_data.column_names  # Essential: removes old long rows
                    )
            # Set format to return tensors after splitting
            self.data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
            print(f"Loaded {len(raw_data)} pre-tokenized examples, split into {len(self.data)} chunks")
        else:
            self.data = raw_data
            if self.is_hf_dataset:
                self.data.set_format(type="torch", columns=["input_ids", "attention_mask"])
            print(f"Loaded {len(self.data)} pre-tokenized examples")
    
    def _split_batch(self, batch):
        """
        batch' is a dict: {'input_ids': [[...], [...]], 'attention_mask': [[...], [...]]}
        """
        new_batch = {"input_ids": [], "attention_mask": [], "labels": []}
        
        # Iterate through each sequence in the batch
        for i in range(len(batch["input_ids"])):
            input_ids = torch.tensor(batch["input_ids"][i])
            attention_mask = torch.tensor(batch["attention_mask"][i])
            
            seq_len = len(input_ids)
            if seq_len == 0 or attention_mask.sum().item() == 0:
                continue

            # Chunking logic
            for start_idx in range(0, seq_len, self.max_seq_length):
                end_idx = start_idx + self.max_seq_length
                chunk_ids = input_ids[start_idx:end_idx]
                chunk_mask = attention_mask[start_idx:end_idx]
                
                # Skip empty/padding chunks
                if chunk_mask.sum().item() == 0:
                    continue

                # Labels and Padding logic
                chunk_labels = chunk_ids.clone()
                chunk_labels[chunk_mask == 0] = -100
                
                curr_len = len(chunk_ids)
                if curr_len < self.max_seq_length:
                    pad_len = self.max_seq_length - curr_len
                    chunk_ids = torch.cat([chunk_ids, torch.zeros(pad_len, dtype=torch.long)])
                    chunk_mask = torch.cat([chunk_mask, torch.zeros(pad_len, dtype=torch.long)])
                    chunk_labels = torch.cat([chunk_labels, torch.full((pad_len,), -100, dtype=torch.long)])

                # Append to our new batch lists - Convert to list for HF dataset compatibility
                new_batch["input_ids"].append(chunk_ids.tolist())
                new_batch["attention_mask"].append(chunk_mask.tolist())
                new_batch["labels"].append(chunk_labels.tolist())

        return new_batch
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        if self.split_long_sequences:
            # Data is already processed as chunks and set_format converts to tensors
            example = self.data[idx]
            return {
                "input_ids": example["input_ids"],
                "attention_mask": example["attention_mask"],
                "labels": example["labels"],
                "dataset_idx": self.dataset_idx,
                "immune_to_masking": self.immune_to_masking,
            }
        else:
            # Original behavior: truncate
            if self.is_hf_dataset:
                example = self.data[idx]
                # Data is already in tensor format due to set_format()
                input_ids = example["input_ids"][:self.max_seq_length]
                attention_mask = example["attention_mask"][:self.max_seq_length]
                
                # Create labels from input_ids if not present
                if "labels" in example:
                    labels = example["labels"][:self.max_seq_length]
                else:
                    labels = input_ids.clone()
                    # Mask padding tokens in labels
                    labels[attention_mask == 0] = -100
                
                return {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                    "dataset_idx": self.dataset_idx,
                    "immune_to_masking": self.immune_to_masking,
                }
            else:
                # Data is already in tensor format
                item = self.data[idx][:self.max_seq_length]
                item["dataset_idx"] = self.dataset_idx
                item["immune_to_masking"] = self.immune_to_masking
                return item


class ConversationalDataset(PreTokenizedDataset):
    """Dataset for pre-tokenized conversational/chat data with metadata."""
    
    def __init__(self, data_path: str, max_seq_length: int = 2048, dataset_name: str = "unknown", split_long_sequences: bool = True, dataset_idx: int = -1, immune_to_masking: bool = False):
        """
        Load pre-tokenized conversational data.
        
        Args:
            data_path: Path to directory containing tokenized data
            max_seq_length: Maximum sequence length
            dataset_name: Name of the source dataset (for tracking)
            split_long_sequences: If True, split sequences longer than max_seq_length into chunks
            dataset_idx: Index of this dataset in mixed dataset configuration
            immune_to_masking: If True, tokens from this dataset are immune to gradient masking
        """
        super().__init__(data_path, max_seq_length, split_long_sequences, dataset_idx, immune_to_masking)
        self.dataset_name = dataset_name
        self.is_chat = True
        
        # Load metadata if available
        metadata_path = Path(data_path).parent / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {"dataset_name": dataset_name, "is_chat": True}
    
    def __getitem__(self, idx):
        # Inherit behavior from PreTokenizedDataset
        item = super().__getitem__(idx)
        # Could add dataset_name to item if needed for logging
        # item["dataset_name"] = self.dataset_name
        return item


class MixedDataset(Dataset):
    """Dataset that mixes multiple datasets with configurable sampling weights."""
    
    def __init__(self, datasets_with_weights: list):
        """
        Create a mixed dataset from multiple source datasets.
        
        Args:
            datasets_with_weights: List of (dataset, weight) tuples
                                  e.g., [(dataset1, 0.5), (dataset2, 0.5)]
        """
        self.datasets = [d for d, _ in datasets_with_weights]
        self.weights = [w for _, w in datasets_with_weights]
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        
        # Store dataset lengths
        self.dataset_lengths = [len(d) for d in self.datasets]
        
        # Calculate cumulative lengths for indexing
        self.cumulative_lengths = []
        cumsum = 0
        for length in self.dataset_lengths:
            cumsum += length
            self.cumulative_lengths.append(cumsum)
        
        # Total length is weighted sum
        self.total_length = sum(self.dataset_lengths)
        
        # Precompute sampling probabilities
        self.dataset_probs = np.array(self.weights)
        
        print(f"Mixed dataset created:")
        for i, (ds, weight) in enumerate(zip(self.datasets, self.weights)):
            ds_name = getattr(ds, 'dataset_name', f'Dataset {i}')
            print(f"  - {ds_name}: {len(ds):,} samples, weight={weight:.2%}")
    
    def __len__(self):
        # Length is sum of all datasets (will sample with replacement effectively)
        return self.total_length
    
    def __getitem__(self, idx):
        """
        Sample from datasets according to their weights.
        For true weighted sampling, we use the idx to seed a choice.
        """
        # Use idx as seed for deterministic sampling
        rng = np.random.RandomState(seed=idx)
        
        # Choose dataset based on weights
        dataset_idx = rng.choice(len(self.datasets), p=self.dataset_probs)
        
        # Choose random sample from selected dataset
        sample_idx = rng.randint(0, self.dataset_lengths[dataset_idx])
        
        # Get item from selected dataset
        return self.datasets[dataset_idx][sample_idx]
