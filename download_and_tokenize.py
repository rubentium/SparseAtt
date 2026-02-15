import argparse
import os
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
import json

# Dataset registry with metadata
DATASET_REGISTRY = {
    "pile": {
        "hf_name": "monology/pile-uncopyrighted",
        "text_field": "text",
        "is_chat": False,
        "description": "The Pile (uncopyrighted subset)"
    },
    "tulu-v2": {
        "hf_name": "allenai/tulu-v2-sft-mixture",
        "text_field": "messages",
        "is_chat": True,
        "description": "Tulu-v2 instruction tuning dataset"
    },
    "openhermes": {
        "hf_name": "teknium/OpenHermes-2.5",
        "text_field": "conversations",
        "is_chat": True,
        "description": "OpenHermes-2.5 conversational dataset"
    },
    "tulu-v3": {
        "hf_name": "allenai/llama-3.1-tulu-3-8b-preference-mixture",
        "config": "default",  # Specify config if needed, or set to None
        "text_field": "chosen",
        "is_chat": True,
        "description": "Tulu-v3.1-8b instruction tuning dataset (newer version with more data)"
    },
    "slimpajama": {
        "hf_name": "DKYoon/SlimPajama-6B",
        "text_field": "text",
        "is_chat": False,
        "description": "SlimPajama 6B token dataset"
    }
    ,
    "fineweb-edu": {
        "hf_name": "HuggingFaceFW/fineweb-edu",
        "text_field": "text",
        "is_chat": False,
        "description": "FineWeb EDU educational web dataset"
    }
}

def get_stream_generator(dataset_name, split, num_samples, config=None):
    """Yields exactly num_samples from the streaming dataset."""
    ds = load_dataset(dataset_name, name=config, split=split, streaming=True)
    # We yield only what we need to avoid massive downloads
    for i, example in enumerate(ds):
        if i >= num_samples:
            break
        yield example

def get_chat_stream_generator(dataset_name, split, num_samples, text_field, config=None):
    """Yields exactly num_samples from a chat dataset with conversation structure.
    
    Only yields the conversation field to avoid schema inconsistencies.
    """
    ds = load_dataset(dataset_name, name=config, split=split, streaming=True)
    yielded = 0
    
    for example in ds:
        if yielded >= num_samples:
            break
        
        # Ensure the example has the conversation field and it's valid
        if text_field not in example or not example[text_field]:
            continue
        
        # Only yield the conversation field to avoid schema mismatch issues
        # Other fields in the dataset might have inconsistent types (null vs string)
        yield {text_field: example[text_field]}
        yielded += 1
        
def format_chat_messages(example, text_field, dataset_name):
    """Convert various chat formats to standard messages format for apply_chat_template."""
    messages = example[text_field]
    
    # Handle different conversation formats
    if isinstance(messages, list):
        # Already in messages format (list of dicts with 'role' and 'content')
        # Standardize role names: ensure they use 'user', 'assistant', 'system'
        standardized = []
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get('role', msg.get('from', 'user'))
                content = msg.get('content', msg.get('value', ''))
                
                # Normalize role names
                if role in ['human', 'user']:
                    role = 'user'
                elif role in ['gpt', 'assistant', 'bot']:
                    role = 'assistant'
                elif role == 'system':
                    role = 'system'
                    
                standardized.append({'role': role, 'content': content})
        return standardized
    elif isinstance(messages, str):
        # Single string - treat as user message
        return [{'role': 'user', 'content': messages}]
    else:
        raise ValueError(f"Unsupported message format: {type(messages)}")

def main():
    parser = argparse.ArgumentParser(
        description="Efficient Dataset Tokenizer with Chat Template Support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download Pile dataset (raw text)
  python download_and_tokenize.py --dataset_name pile --output data/pile --num_shards 100
  
  # Download Tulu-v2 with chat templates (80/20 split)
  python download_and_tokenize.py --dataset_name tulu-v2 --output data/tulu \\
      --num_shards 50 --apply_chat_template --split_ratio 0.8
  
  # Download OpenHermes with chat templates
  python download_and_tokenize.py --dataset_name openhermes --output data/openhermes \\
      --num_shards 30 --apply_chat_template --split_ratio 0.8

Available datasets: {}
        """.format(", ".join(DATASET_REGISTRY.keys()))
    )
    parser.add_argument("--dataset_name", type=str, default="pile",
                        choices=list(DATASET_REGISTRY.keys()),
                        help="Dataset name from registry")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Override with custom HuggingFace dataset path")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory base (will create _train and _val subdirs if splitting)")
    parser.add_argument("--tokenizer", type=str, default="../qwen3_06b_base",
                        help="Path to tokenizer")
    parser.add_argument("--max_length", type=int, default=2048,
                        help="Maximum sequence length")
    parser.add_argument("--num_shards", type=int, default=500,
                        help="Units of 10k rows to download")
    parser.add_argument("--num_proc", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="Number of parallel workers")
    parser.add_argument("--split_ratio", type=float, default=0.8,
                        help="Train/val split ratio (0.8 = 80%% train, 20%% val)")
    parser.add_argument("--apply_chat_template", action="store_true",
                        help="Apply chat template using tokenizer.apply_chat_template()")
    parser.add_argument("--no_split", action="store_true",
                        help="Don't split into train/val, save all data together")
    args = parser.parse_args()

    # Get dataset info from registry
    dataset_info = DATASET_REGISTRY[args.dataset_name]
    dataset_hf_name = args.dataset if args.dataset else dataset_info["hf_name"]
    text_field = dataset_info["text_field"]
    is_chat = dataset_info["is_chat"]
    
    # Auto-enable chat template for chat datasets if not explicitly disabled
    if is_chat and not args.apply_chat_template:
        print(f"Note: {args.dataset_name} is a chat dataset. Consider using --apply_chat_template")
    
    # Setup paths and Tokenizer
    out_dir = Path(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Check if tokenizer supports chat template
    if args.apply_chat_template and not hasattr(tokenizer, 'chat_template'):
        print("Warning: Tokenizer doesn't have chat_template attribute. Will use default formatting.")
        args.apply_chat_template = False

    # Download phase
    total_samples = args.num_shards * 10_000
    print(f"\n{'='*80}")
    print(f"DOWNLOADING {dataset_info['description']}")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_hf_name}")
    print(f"Samples: {total_samples:,}")
    print(f"Chat template: {'Yes' if args.apply_chat_template else 'No'}")
    print(f"Split: {'No split (full dataset)' if args.no_split else f'{args.split_ratio:.0%} train / {1-args.split_ratio:.0%} val'}")
    print(f"{'='*80}\n")
    
    # Choose appropriate generator
    if is_chat and args.apply_chat_template:
        raw_ds = Dataset.from_generator(
            get_chat_stream_generator,
            gen_kwargs={
                "dataset_name": dataset_hf_name,
                "config": dataset_info.get("config", None),
                "split": "train",
                "num_samples": total_samples,
                "text_field": text_field
            }
        )
    else:
        raw_ds = Dataset.from_generator(
            get_stream_generator,
            gen_kwargs={
                "dataset_name": dataset_hf_name,
                "config": dataset_info.get("config", None),
                "split": "train",
                "num_samples": total_samples
            }
        )
    
    print(f"Downloaded {len(raw_ds):,} examples")
    
    # Split into train/val before tokenization (more efficient)
    if not args.no_split:
        train_size = int(len(raw_ds) * args.split_ratio)
        val_size = len(raw_ds) - train_size
        
        # Use indices for splitting
        train_indices = list(range(train_size))
        val_indices = list(range(train_size, len(raw_ds)))
        
        train_ds = raw_ds.select(train_indices)
        val_ds = raw_ds.select(val_indices)
        
        print(f"Split: {len(train_ds):,} train, {len(val_ds):,} val")
        datasets_to_process = [("train", train_ds), ("val", val_ds)]
    else:
        datasets_to_process = [("full", raw_ds)]
    
    # Process each split
    for split_name, dataset in datasets_to_process:
        print(f"\n{'='*80}")
        print(f"PROCESSING {split_name.upper()} SPLIT")
        print(f"{'='*80}\n")
        
        # Tokenization phase
        print(f"--- Tokenizing with {args.num_proc} workers ---")
        
        if args.apply_chat_template and is_chat:
            # Chat template tokenization
            def tokenize_chat_fn(batch):
                tokenized_batch = {"input_ids": [], "attention_mask": []}
                for example_messages in batch[text_field]:
                    # Format messages to standard format
                    try:
                        messages = format_chat_messages(
                            {text_field: example_messages},
                            text_field,
                            args.dataset_name
                        )
                        
                        # Apply chat template
                        tokenized = tokenizer.apply_chat_template(
                            messages,
                            truncation=True,
                            max_length=args.max_length,
                            padding="max_length",
                            return_tensors="pt",
                            return_dict=True
                        )
                        
                        tokenized_batch["input_ids"].append(tokenized["input_ids"][0].tolist())
                        tokenized_batch["attention_mask"].append(tokenized["attention_mask"][0].tolist())
                    except Exception as e:
                        print(f"Warning: Failed to process conversation: {e}")
                        # Fallback: create empty sequence
                        tokenized_batch["input_ids"].append([tokenizer.pad_token_id] * args.max_length)
                        tokenized_batch["attention_mask"].append([0] * args.max_length)
                
                return tokenized_batch
            
            tokenized_ds = dataset.map(
                tokenize_chat_fn,
                batched=True,
                batch_size=100,  # Smaller batch size for chat processing
                num_proc=args.num_proc,
                remove_columns=dataset.column_names,
                desc=f"Tokenizing {split_name}"
            )
        else:
            # Standard text tokenization
            def tokenize_fn(batch):
                return tokenizer(
                    batch[text_field],
                    truncation=True,
                    max_length=args.max_length,
                    padding="max_length"
                )
            
            tokenized_ds = dataset.map(
                tokenize_fn,
                batched=True,
                num_proc=args.num_proc,
                remove_columns=dataset.column_names,
                desc=f"Tokenizing {split_name}"
            )
        
        # Save phase
        if args.no_split:
            save_dir = out_dir
        else:
            save_dir = Path(str(out_dir) + f"_{split_name}")
        
        save_dir.mkdir(parents=True, exist_ok=True)
        tokenized_path = save_dir / "tokenized"
        
        print(f"--- Saving to {save_dir} ---")
        tokenized_ds.save_to_disk(str(tokenized_path))
        
        # Save metadata
        metadata = {
            "dataset_name": args.dataset_name,
            "dataset_hf_path": dataset_hf_name,
            "samples": len(tokenized_ds),
            "max_length": args.max_length,
            "tokenizer": args.tokenizer,
            "is_chat": is_chat,
            "chat_template_applied": args.apply_chat_template,
            "split": split_name if not args.no_split else "full",
            "split_ratio": args.split_ratio if not args.no_split else 1.0
        }
        
        with open(save_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved {len(tokenized_ds):,} examples to {tokenized_path}")
    
    print(f"\n{'='*80}")
    print("DONE!")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    main()