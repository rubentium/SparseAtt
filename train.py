"""
Training script for Qwen3 with multi-GPU support, wandb logging, and flash attention.

Usage:
    # Single GPU
    python train.py --config train_config.json
    
    # Multi-GPU with torchrun
    torchrun --nproc_per_node=4 train.py --config train_config.json
    
    # Multi-GPU with accelerate
    accelerate launch train.py --config train_config.json
"""

import argparse
import json
import os
import math
import sys
import time
import wandb
from pathlib import Path
from datetime import datetime
from typing import Optional, Union
from dataclasses import dataclass
from datasets import load_from_disk

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from config import Qwen3Config
from model import Qwen3ForCausalLM, load_tokenizer
from token_gradient_manager import TokenGradientManager, GradientFilterConfig, ThresholdScheduler
from dataset_handlers import TextDataset, PreTokenizedDataset, ConversationalDataset, MixedDataset

import torch._functorch.aot_autograd
torch._functorch.aot_autograd.config.donated_buffer = False
torch._dynamo.config.capture_scalar_outputs = True
torch.set_float32_matmul_precision('high')

try: 
    from flash_attn import flash_attn_func
except ImportError:
    flash_attn_func = None
    print("flash_attn not available. Flash attention will be disabled.")

try:
    from torchinfo import summary
except ImportError:
    summary = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@dataclass
class TrainConfig:
    """Training configuration loaded from JSON."""
    # Model
    model_path: str = "../qwen3_06b_base"
    model_dtype: str = "bfloat16"
    init_from_scratch: bool = False
    
    # Data
    train_path: str = "./data/sample/sample.jsonl"
    val_path: Optional[str] = None
    max_seq_length: int = 512
    num_workers: int = 8
    split_long_sequences: bool = False  # Split sequences longer than max_seq_length into chunks
    
    # Multi-dataset mixing (new)
    dataset_mixing_mode: str = "single"  # "single" or "mixed"
    datasets: Optional[list] = None  # List of {"path": str, "weight": float, "type": str, "name": str}
    # Example: [{"path": "data/tulu_train", "weight": 0.5, "type": "chat", "name": "tulu-v2"},
    #           {"path": "data/openhermes_train", "weight": 0.5, "type": "chat", "name": "openhermes"}]
    
    # Independent validation datasets (optional)
    val_datasets: Optional[list] = None  # Same format as datasets, but for validation only
    # If set, overrides val_path from datasets. Allows training on one dataset, validating on a mix.
    # Example: [{"path": "data/tulu_val", "weight": 0.5, "type": "chat", "name": "tulu-v2"},
    #           {"path": "data/openhermes_val", "weight": 0.5, "type": "chat", "name": "openhermes"}]
    
    # Training
    output_dir: str = "./checkpoints"
    resume_from_checkpoint: Optional[str] = None  # Path to checkpoint dir to resume from
    resume_weights_only: bool = False  # If true, only load model weights (no optimizer, scheduler, step, or gradient filter)
    resume_weights_and_filter_only: bool = False  # If true, only load model weights and gradient filter, reset optimizer/scheduler
    num_epochs: int = 1  # Only used if max_steps is None (not recommended with continuous loop)
    max_steps: Optional[int] = None  # Primary training limit - will loop through data until reached
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    lr_scheduler: str = "cosine"
    max_grad_norm: float = 1.0
    save_steps: Union[int, None] = None
    eval_steps: int = 500
    eval_batches: int = 100
    logging_steps: int = 10
    seed: int = 42
    verbose: bool = False
    checkpoint_activations: bool = True
    
    # Distributed
    strategy: str = "ddp"
    mixed_precision: str = "bf16"
    
    # Wandb
    wandb_enabled: bool = True
    wandb_project: str = "qwen3-training"
    wandb_name: Optional[str] = None
    wandb_tags: Union[list, None] = None
    wandb_continued: bool = False  # If true, will continue in same wandb run when resuming from checkpoint. Otherwise, starts new run.
    
    # Flash attention
    flash_attention: bool = True
    
    # Gradient filtering
    gradient_filter_enabled: bool = False
    gradient_filter_window_size: int = 100
    gradient_filter_n_upper: float = 3.0
    gradient_filter_n_lower: float = 3.0
    gradient_filter_warmup_steps: int = 50
    gradient_filter_min_window_size: int = 10
    gradient_filter_sync_distributed: bool = True
    gradient_filter_log_every: int = 10
    end_upper_threshold: float = 0.5
    end_lower_threshold: float = 0.5
    
    @classmethod
    def from_json(cls, path: str) -> "TrainConfig":
        with open(path, "r") as f:
            data = json.load(f)
        
        config = cls()
        
        # Flatten nested config
        if "model" in data:
            config.model_path = data["model"].get("path", config.model_path)
            config.model_dtype = data["model"].get("dtype", config.model_dtype)
            config.init_from_scratch = data["model"].get("init_from_scratch", config.init_from_scratch)
        
        if "data" in data:
            config.train_path = data["data"].get("train_path", config.train_path)
            config.val_path = data["data"].get("val_path", config.val_path)
            config.max_seq_length = data["data"].get("max_seq_length", config.max_seq_length)
            config.num_workers = data["data"].get("num_workers", config.num_workers)
            config.split_long_sequences = data["data"].get("split_long_sequences", config.split_long_sequences)
            config.dataset_mixing_mode = data["data"].get("dataset_mixing_mode", config.dataset_mixing_mode)
            config.datasets = data["data"].get("datasets", config.datasets)
            config.val_datasets = data["data"].get("val_datasets", config.val_datasets)
            config.split_long_sequences = data["data"].get("split_long_sequences", config.split_long_sequences)
        
        if "training" in data:
            t = data["training"]
            config.output_dir = t.get("output_dir", config.output_dir)
            config.resume_from_checkpoint = t.get("resume_from_checkpoint", config.resume_from_checkpoint)
            config.resume_weights_only = t.get("resume_weights_only", config.resume_weights_only)
            config.resume_weights_and_filter_only = t.get("resume_weights_and_filter_only", config.resume_weights_and_filter_only)
            config.num_epochs = t.get("num_epochs", config.num_epochs)
            config.max_steps = t.get("max_steps", config.max_steps)
            config.per_device_batch_size = t.get("per_device_batch_size", config.per_device_batch_size)
            config.gradient_accumulation_steps = t.get("gradient_accumulation_steps", config.gradient_accumulation_steps)
            config.learning_rate = t.get("learning_rate", config.learning_rate)
            config.weight_decay = t.get("weight_decay", config.weight_decay)
            config.warmup_steps = t.get("warmup_steps", config.warmup_steps)
            config.lr_scheduler = t.get("lr_scheduler", config.lr_scheduler)
            config.max_grad_norm = t.get("max_grad_norm", config.max_grad_norm)
            config.save_steps = t.get("save_steps", config.save_steps)
            config.eval_steps = t.get("eval_steps", config.eval_steps)
            config.eval_batches = t.get("eval_batches", config.eval_batches)
            config.logging_steps = t.get("logging_steps", config.logging_steps)
            config.seed = t.get("seed", config.seed)
            config.verbose = t.get("verbose", config.verbose)
            config.checkpoint_activations = t.get("checkpoint_activations", config.checkpoint_activations)
        if "distributed" in data:
            config.strategy = data["distributed"].get("strategy", config.strategy)
            config.mixed_precision = data["distributed"].get("mixed_precision", config.mixed_precision)
        
        if "wandb" in data:
            config.wandb_enabled = data["wandb"].get("enabled", config.wandb_enabled)
            config.wandb_project = data["wandb"].get("project", config.wandb_project)
            config.wandb_name = data["wandb"].get("name", config.wandb_name)
            config.wandb_tags = data["wandb"].get("tags", config.wandb_tags)
            config.wandb_continued = data["wandb"].get("continued", config.wandb_continued)
        
        config.flash_attention = data.get("flash_attention", config.flash_attention)
        
        if "gradient_filter" in data:
            gf = data["gradient_filter"]
            config.gradient_filter_enabled = gf.get("enabled", config.gradient_filter_enabled)
            config.gradient_filter_window_size = gf.get("window_size", config.gradient_filter_window_size)
            config.gradient_filter_n_upper = gf.get("n_upper", config.gradient_filter_n_upper)
            config.gradient_filter_n_lower = gf.get("n_lower", config.gradient_filter_n_lower)
            config.gradient_filter_warmup_steps = gf.get("warmup_steps", config.gradient_filter_warmup_steps)
            config.gradient_filter_min_window_size = gf.get("min_window_size", config.gradient_filter_min_window_size)
            config.gradient_filter_sync_distributed = gf.get("sync_distributed", config.gradient_filter_sync_distributed)
            config.gradient_filter_log_every = gf.get("log_every_n_steps", config.gradient_filter_log_every)
            config.end_upper_threshold = gf.get("end_upper_threshold", config.end_upper_threshold)
            config.end_lower_threshold = gf.get("end_lower_threshold", config.end_lower_threshold)
        
        return config


def get_lr_scheduler(optimizer, config: TrainConfig, num_training_steps: int):
    """Create learning rate scheduler."""
    
    num_warmup_steps = config.warmup_steps
    
    if config.lr_scheduler == "cosine":
        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    elif config.lr_scheduler == "linear":
        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))
    else:  # constant
        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return 1.0
    
    return LambdaLR(optimizer, lr_lambda)


def setup_distributed():
    """Setup distributed training."""
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        
        return rank, local_rank, world_size
    else:
        return 0, 0, 1


def is_main_process(rank: int) -> bool:
    return rank == 0


def evaluate(model, eval_loader, device, config: TrainConfig, rank: int):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    num_batches = 0
    
    # Limit evaluation to eval_batches * gradient_accumulation_steps
    max_eval_batches = config.eval_batches * config.gradient_accumulation_steps
    
    autocast_dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16
    
    with torch.no_grad():
        for batch in eval_loader:
            if num_batches >= max_eval_batches:
                break
                
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            with torch.amp.autocast("cuda", dtype=autocast_dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs["loss"]
            
            total_loss += loss.item()
            total_tokens += attention_mask.sum().item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    # Sync across processes if distributed
    if torch.distributed.is_initialized():
        loss_tensor = torch.tensor([total_loss, num_batches], device=device)
        torch.distributed.all_reduce(loss_tensor)
        avg_loss = loss_tensor[0].item() / loss_tensor[1].item() if loss_tensor[1].item() > 0 else 0.0
    
    # Calculate perplexity
    perplexity = math.exp(avg_loss) if avg_loss < 100 else float('inf')
    
    model.train()
    return avg_loss, perplexity


def load_checkpoint(checkpoint_path: str, model, optimizer, scheduler, device, rank: int, grad_manager: Optional[TokenGradientManager] = None, weights_only: bool = False, weights_and_filter_only: bool = False):
    """Load model checkpoint and training state.
    
    Args:
        checkpoint_path: Path to checkpoint directory
        model: Model to load weights into
        optimizer: Optimizer to load state into (skipped if weights_only or weights_and_filter_only=True)
        scheduler: Scheduler to load state into (skipped if weights_only or weights_and_filter_only=True)
        device: Device to load tensors to
        rank: Process rank
        grad_manager: Gradient manager to load state into (skipped if weights_only=True, loaded if weights_and_filter_only=True)
        weights_only: If True, only load model weights (no optimizer, scheduler, step, or gradient filter)
        weights_and_filter_only: If True, only load model weights and gradient filter,
                                skip optimizer/scheduler/step (starts from step 0)
    
    Returns:
        step: Global step from checkpoint (0 if weights_only or weights_and_filter_only=True)
        wandb_run_id: WandB run ID from checkpoint (None if weights_only or weights_and_filter_only=True)
    """
    if is_main_process(rank):
        if weights_only:
            print(f"Loading weights only from {checkpoint_path}...")
        elif weights_and_filter_only:
            print(f"Loading weights and gradient filter only from {checkpoint_path}...")
        else:
            print(f"Loading checkpoint from {checkpoint_path}...")
    
    checkpoint_dir = Path(checkpoint_path)
    
    # Load model weights
    model_path = checkpoint_dir / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    
    model_state = torch.load(model_path, map_location=device)
    if hasattr(model, "module"):
        model.module.load_state_dict(model_state)
    else:
        model.load_state_dict(model_state)
    
    # Load gradient manager state if present (skip if weights_only, load if weights_and_filter_only)
    if grad_manager is not None and not weights_only:
        grad_manager_path = checkpoint_dir / "gradient_manager.pt"
        if grad_manager_path.exists():
            grad_manager_state = torch.load(grad_manager_path, map_location=device)
            grad_manager.load_state_dict(grad_manager_state)
            if is_main_process(rank):
                print("Loaded gradient manager state")
        elif is_main_process(rank):
            print("Warning: Gradient manager state not found in checkpoint")
    
    # Skip optimizer/scheduler/step loading if only loading weights
    if weights_only or weights_and_filter_only:
        if is_main_process(rank):
            mode = "weights only" if weights_only else "weights and gradient filter"
            print(f"Starting training from step 0 with fresh optimizer/scheduler ({mode} loaded)")
        return 0, None
    
    # Load training state (optimizer, scheduler, step)
    training_state_path = checkpoint_dir / "training_state.pt"
    if not training_state_path.exists():
        raise FileNotFoundError(f"Training state not found: {training_state_path}")
    
    training_state = torch.load(training_state_path, map_location=device)
    optimizer.load_state_dict(training_state["optimizer"])
    scheduler.load_state_dict(training_state["scheduler"])
    step = training_state["step"]
    
    # Load wandb run ID if present (for resuming)
    wandb_run_id = training_state.get("wandb_run_id", None)
    if wandb_run_id and is_main_process(rank):
        print(f"Found wandb run ID: {wandb_run_id}")
    
    if is_main_process(rank):
        print(f"Resumed from checkpoint at step {step}")

    return step, wandb_run_id


def save_checkpoint(model, optimizer, scheduler, step, config: TrainConfig, rank: int, grad_manager: Optional[TokenGradientManager] = None):
    """Save model checkpoint."""
    if not is_main_process(rank):
        return
    
    checkpoint_dir = Path(config.output_dir) / f"checkpoint-{step}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Get model state dict (handle DDP)
    model_to_save = model.module if hasattr(model, "module") else model
    
    # Save model
    torch.save(model_to_save.state_dict(), checkpoint_dir / "model.pt")
    
    # Save optimizer and scheduler
    training_state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
    }
    
    # Save wandb run ID if wandb is enabled (for resuming)
    if config.wandb_enabled:
        try:
            if wandb.run is not None:
                training_state["wandb_run_id"] = wandb.run.id
                if is_main_process(rank):
                    print(f"Saved wandb run ID: {wandb.run.id}")
        except (ImportError, AttributeError):
            pass  # wandb not available or not initialized
    
    torch.save(training_state, checkpoint_dir / "training_state.pt")
    
    # Save gradient manager state
    if grad_manager is not None and config.gradient_filter_enabled:
        torch.save(grad_manager.state_dict(), checkpoint_dir / "gradient_manager.pt")
    
    # Save config
    model_to_save.config.to_json = lambda: vars(model_to_save.config)
    with open(checkpoint_dir / "config.json", "w") as f:
        json.dump(vars(model_to_save.config), f, indent=2, default=str)
    
    print(f"Saved checkpoint to {checkpoint_dir}")


def train(config: TrainConfig):
    """Main training function."""
    # Setup distributed
    rank, local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    # Set seed
    torch.manual_seed(config.seed + rank)
    
    # Generate unique run ID and update output directory
    # Also load wandb run ID if resuming from checkpoint
    wandb_run_id = None
    if config.resume_from_checkpoint:
        # Load wandb run ID from checkpoint (if available)
        training_state_path = Path(config.resume_from_checkpoint) / "training_state.pt"
        if training_state_path.exists():
            try:
                training_state = torch.load(training_state_path, map_location="cpu")
                wandb_run_id = training_state.get("wandb_run_id", None)
                if wandb_run_id and is_main_process(rank):
                    print(f"Found wandb run ID for resuming: {wandb_run_id}")
            except Exception as e:
                if is_main_process(rank):
                    print(f"Warning: Could not load wandb run ID from checkpoint: {e}")
        
        # Decide on output directory based on wandb_continued flag
        # Note: weights_only or weights_and_filter_only always starts a new run
        if config.wandb_continued and not config.resume_weights_only and not config.resume_weights_and_filter_only:
            # Continue in same run: use same output directory
            config.output_dir = str(Path(config.resume_from_checkpoint).parent)
            if is_main_process(rank):
                print(f"Resuming: Using existing output directory {config.output_dir}")
        else:
            # Start new run: create new output directory
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            config.output_dir = os.path.join(config.output_dir, f"run_{run_id}")
            wandb_run_id = None  # Don't resume old wandb run
            if is_main_process(rank) and config.save_steps is not None:
                print(f"New W&B run (from checkpoint): Checkpoints will be saved to {config.output_dir}")
                Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    else:
        # Create new run with unique ID
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        config.output_dir = os.path.join(config.output_dir, f"run_{run_id}")
        if is_main_process(rank) and config.save_steps is not None:
            print(f"New run: Checkpoints will be saved to {config.output_dir}")
            Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize wandb
    if config.wandb_enabled and is_main_process(rank):
        if wandb_run_id and config.wandb_continued:
            # Resume existing wandb run
            wandb.init(
                id=wandb_run_id,
                resume="must",
                project=config.wandb_project,
                name=config.wandb_name,
                tags=config.wandb_tags,
                config=vars(config),
            )
            print(f"Resumed wandb run: {wandb_run_id}")
        else:
            # Create new wandb run
            wandb.init(
                project=config.wandb_project,
                name=config.wandb_name,
                tags=config.wandb_tags,
                config=vars(config),
            )
    
    # Load tokenizer
    if is_main_process(rank):
        print(f"Loading tokenizer from {config.model_path}...")
    tokenizer = load_tokenizer(config.model_path)
    
    # Set padding token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    dtype = torch.bfloat16 if config.model_dtype == "bfloat16" else torch.float16
    
    # Determine model loading strategy
    if config.resume_from_checkpoint:
        # When resuming, load config from checkpoint
        if is_main_process(rank):
            print(f"Resuming from checkpoint: {config.resume_from_checkpoint}")
        checkpoint_config_path = os.path.join(config.resume_from_checkpoint, "config.json")
        model_config = Qwen3Config.from_json(checkpoint_config_path)
        model_config.checkpoint_activations = config.checkpoint_activations
        model = Qwen3ForCausalLM(model_config)
        model = model.to(device=device, dtype=dtype)
        
        # Model weights will be loaded later along with optimizer/scheduler
    elif config.init_from_scratch:
        if is_main_process(rank):
            print(f"Initializing model from scratch (random weights)...")
        # Load config from pretrained path but initialize with random weights
        config_path = os.path.join(config.model_path, "config.json")
        model_config = Qwen3Config.from_json(config_path)
        model_config.checkpoint_activations = config.checkpoint_activations
        model = Qwen3ForCausalLM(model_config)
        model = model.to(device=device, dtype=dtype)
    else:
        if is_main_process(rank):
            print(f"Loading pretrained model from {config.model_path}...")
        model = Qwen3ForCausalLM.from_pretrained(
            config.model_path,
            device=device,
            dtype=dtype,
        )
        model.config.checkpoint_activations = config.checkpoint_activations
        model.model.checkpoint_activations = config.checkpoint_activations
    
    model = torch.compile(model)
    
    # Print model architecture
    if is_main_process(rank):
        print()
        print("\n" + "=" * 80)
        print("MODEL ARCHITECTURE")
        print("=" * 80)
        print(f"Model config:")
        print(f"  vocab_size: {model.config.vocab_size}")
        print(f"  hidden_size: {model.config.hidden_size}")
        print(f"  num_hidden_layers: {model.config.num_hidden_layers}")
        print(f"  num_attention_heads: {model.config.num_attention_heads}")
        print(f"  num_key_value_heads: {model.config.num_key_value_heads}")
        print(f"  head_dim: {model.config.head_dim}")
        print(f"  intermediate_size: {model.config.intermediate_size}")
        print(f"  max_position_embeddings: {model.config.max_position_embeddings}")
        print(f"  rope_theta: {model.config.rope_theta}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nParameter count:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Non-trainable parameters: {total_params - trainable_params:,}")
        print(f"  Model size (BF16): {total_params * 2 / 1e9:.2f} GB")
        
        # Print detailed layer summary if torchinfo is available
        if summary is not None and config.verbose:
            print("\n" + "-" * 80)
            print("LAYER-BY-LAYER SUMMARY")
            print("-" * 80)
            try:
                summary(
                    model,
                    input_size=(config.per_device_batch_size, config.max_seq_length),
                    dtypes=[torch.long],
                    col_names=["input_size", "output_size", "num_params", "trainable"],
                    depth=3,
                    verbose=config.verbose,
                )
            except Exception as e:
                print(f"Could not generate detailed summary: {e}")
        
        print("=" * 80 + "\n")
    
    # Enable flash attention if requested
    if config.flash_attention:
        _enable_flash_attention(model)
    
    # Wrap with DDP
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    
    # Custom collate function to handle immunity masks
    def collate_with_immunity(batch):
        """Custom collate function that preserves immunity metadata."""
        # Stack standard fields
        input_ids = torch.stack([item["input_ids"] for item in batch])
        attention_mask = torch.stack([item["attention_mask"] for item in batch])
        labels = torch.stack([item["labels"] for item in batch])
        
        # Extract immunity flags (default to False if not present)
        immunity_flags = [item.get("immune_to_masking", False) for item in batch]
        immunity_mask = torch.tensor(immunity_flags, dtype=torch.bool)
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "immunity_mask": immunity_mask,
        }
    
    # Create dataset and dataloader
    if is_main_process(rank):
        print(f"\n{'='*80}")
        print("LOADING DATASETS")
        print(f"{'='*80}")
        print(f"Mode: {config.dataset_mixing_mode}")
    
    # Helper function to load a single dataset with type detection
    def load_single_dataset(data_path: str, dataset_name: str = "unknown", dataset_type: str = "auto", dataset_idx: int = -1, immune_to_masking: bool = False):
        """Load a single dataset with automatic type detection."""
        # Check if data is pre-tokenized
        is_pretokenized = False
        is_chat = False
        
        # First, always check for and adjust path to tokenized subdirectory if it exists
        if os.path.isdir(data_path):
            # Check for tokenized data in subdirectory (common from download script)
            if os.path.exists(os.path.join(data_path, "tokenized/dataset_info.json")):
                data_path = os.path.join(data_path, "tokenized")
                is_pretokenized = True
            
            # Check for metadata (saved alongside tokenized dir)
            parent_dir = os.path.dirname(data_path) if data_path.endswith("/tokenized") else data_path
            metadata_path = os.path.join(parent_dir, "metadata.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
                    is_chat = metadata.get("is_chat", False)
                    is_pretokenized = True
            # Check if current path is an HF dataset with tokenized columns
            elif os.path.exists(os.path.join(data_path, "dataset_info.json")):
                try:
                    dataset_test = load_from_disk(data_path)
                    if "input_ids" in dataset_test.column_names:
                        is_pretokenized = True
                except:
                    pass
        elif data_path.endswith(".pt"):
            is_pretokenized = True
        
        # Override with explicit type if provided
        if dataset_type == "chat":
            is_chat = True
            is_pretokenized = True
        elif dataset_type == "pretokenized":
            is_pretokenized = True
        elif dataset_type == "text":
            is_pretokenized = False
        
        # Load appropriate dataset class
        if is_pretokenized:
            if is_chat:
                return ConversationalDataset(
                    data_path, 
                    max_seq_length=config.max_seq_length, 
                    dataset_name=dataset_name,
                    split_long_sequences=config.split_long_sequences,
                    dataset_idx=dataset_idx,
                    immune_to_masking=immune_to_masking,
                )
            else:
                return PreTokenizedDataset(
                    data_path, 
                    max_seq_length=config.max_seq_length,
                    split_long_sequences=config.split_long_sequences,
                    dataset_idx=dataset_idx,
                    immune_to_masking=immune_to_masking,
                )
        else:
            return TextDataset(
                data_path, 
                tokenizer, 
                max_seq_length=config.max_seq_length,
                dataset_idx=dataset_idx,
                immune_to_masking=immune_to_masking,
            )
    
    # Load datasets based on mode
    if config.dataset_mixing_mode == "mixed" and config.datasets:
        # Mixed mode: load multiple datasets with weights
        if is_main_process(rank):
            print(f"\nLoading {len(config.datasets)} training datasets:")
        
        train_datasets_with_weights = []
        val_datasets_with_weights = []
        
        for idx, ds_config in enumerate(config.datasets):
            ds_path = ds_config["path"]
            ds_weight = ds_config.get("weight", 1.0)
            ds_type = ds_config.get("type", "auto")
            ds_name = ds_config.get("name", os.path.basename(ds_path))
            ds_immune = ds_config.get("immune_to_masking", False)
            
            if is_main_process(rank):
                immune_str = " [IMMUNE]" if ds_immune else ""
                print(f"  - {ds_name}: {ds_path} (weight={ds_weight}, type={ds_type}){immune_str}")
            
            # Load train dataset
            train_ds = load_single_dataset(ds_path, ds_name, ds_type, dataset_idx=idx, immune_to_masking=ds_immune)
            train_datasets_with_weights.append((train_ds, ds_weight))
            
            # Load validation dataset (assume _val suffix or separate path)
            val_path = ds_config.get("val_path")
            if val_path is None:
                # Auto-detect: replace _train with _val
                if ds_path.endswith("_train"):
                    val_path = ds_path[:-6] + "_val"
                elif ds_path.endswith("_train/"):
                    val_path = ds_path[:-7] + "_val/"
                elif "/train" in ds_path:
                    val_path = ds_path.replace("/train", "/val")
                else:
                    # Fallback: try adding _val suffix
                    val_path = ds_path.rstrip("/") + "_val"
            
            if os.path.exists(val_path) or os.path.exists(os.path.join(val_path, "tokenized")):
                val_ds = load_single_dataset(val_path, ds_name, ds_type, dataset_idx=idx, immune_to_masking=ds_immune)
                val_datasets_with_weights.append((val_ds, ds_weight))
            else:
                if is_main_process(rank):
                    print(f"    Warning: No validation set found at {val_path}, will split train set")
                # Split train dataset 80/20
                train_size = int(0.8 * len(train_ds))
                val_size = len(train_ds) - train_size
                generator = torch.Generator().manual_seed(config.seed)
                train_subset, val_subset = torch.utils.data.random_split(
                    train_ds, [train_size, val_size], generator=generator
                )
                # Replace train_ds with subset
                train_datasets_with_weights[-1] = (train_subset, ds_weight)
                val_datasets_with_weights.append((val_subset, ds_weight))
        
        # Create mixed training dataset
        train_dataset = MixedDataset(train_datasets_with_weights)
        
        # Check if we have independent validation datasets
        if config.val_datasets:
            # Use independent validation dataset configuration
            if is_main_process(rank):
                print(f"\nLoading {len(config.val_datasets)} validation datasets (independent):")
            
            val_datasets_with_weights = []
            for val_idx, val_config in enumerate(config.val_datasets):
                val_path = val_config["path"]
                val_weight = val_config.get("weight", 1.0)
                val_type = val_config.get("type", "auto")
                val_name = val_config.get("name", os.path.basename(val_path))
                val_immune = val_config.get("immune_to_masking", False)
                
                if is_main_process(rank):
                    immune_str = " [IMMUNE]" if val_immune else ""
                    print(f"  - {val_name}: {val_path} (weight={val_weight}, type={val_type}){immune_str}")
                
                val_ds = load_single_dataset(val_path, val_name, val_type, dataset_idx=val_idx, immune_to_masking=val_immune)
                val_datasets_with_weights.append((val_ds, val_weight))
            
            val_dataset = MixedDataset(val_datasets_with_weights)
        else:
            # Use mirrored validation from training datasets (old behavior)
            val_dataset = MixedDataset(val_datasets_with_weights)
        
        if is_main_process(rank):
            print(f"\nMixed training dataset: {len(train_dataset):,} samples")
            print(f"Mixed validation dataset: {len(val_dataset):,} samples")
            if config.val_datasets:
                print(f"  (Using independent validation datasets)")
    
    else:
        # Single mode: backward compatible with train_path
        if is_main_process(rank):
            print(f"\nLoading single dataset from {config.train_path}...")
        
        full_dataset = load_single_dataset(config.train_path, "single_dataset", "auto", dataset_idx=0, immune_to_masking=False)
        
        # Do 80/20 train/val split
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        
        # Set seed for reproducible split
        generator = torch.Generator().manual_seed(config.seed)
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size], generator=generator
        )
        
        if is_main_process(rank):
            print(f"Dataset split: {train_size:,} train, {val_size:,} validation")
    
    if is_main_process(rank):
        print(f"{'='*80}\n")
    
    # Create train dataloader
    if world_size > 1:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    else:
        train_sampler = None
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.per_device_batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if config.num_workers > 0 else False,
        prefetch_factor=2 if config.num_workers > 0 else None,
        collate_fn=collate_with_immunity,
    )
    
    # Create validation dataloader
    if world_size > 1:
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    else:
        val_sampler = None
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.per_device_batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True if config.num_workers > 0 else False,
        prefetch_factor=2 if config.num_workers > 0 else None,
        collate_fn=collate_with_immunity,
    )
    
    # Calculate training steps
    num_update_steps_per_epoch = len(train_loader) // config.gradient_accumulation_steps
    num_training_steps = config.max_steps if config.max_steps else (num_update_steps_per_epoch * config.num_epochs)
    
    if is_main_process(rank):
        print(f"Training examples: {len(train_dataset)}")
        print(f"Validation examples: {len(val_dataset)}")
        print(f"Steps per epoch: {num_update_steps_per_epoch}")
        print(f"Total training steps: {num_training_steps}")
        print(f"Training will loop through data until {num_training_steps} steps are reached")
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
        fused=True
    )
    
    # Create scheduler
    scheduler = get_lr_scheduler(optimizer, config, num_training_steps)
    
    # Initialize gradient filter manager
    grad_manager = None
    if config.gradient_filter_enabled:
        filter_config = GradientFilterConfig(
            enabled=config.gradient_filter_enabled,
            window_size=config.gradient_filter_window_size,
            n_upper=config.gradient_filter_n_upper,
            n_lower=config.gradient_filter_n_lower,
            warmup_steps=config.gradient_filter_warmup_steps,
            min_window_size=config.gradient_filter_min_window_size,
            sync_distributed=config.gradient_filter_sync_distributed,
            log_every_n_steps=config.gradient_filter_log_every,
        )
        grad_manager = TokenGradientManager(
            config=filter_config,
            device=device,
            rank=rank,
            world_size=world_size,
        )
        
        threshold_upper_scheduler = ThresholdScheduler(
            total_training_steps=num_training_steps,
            start_coefficient=config.gradient_filter_n_upper,
            end_coefficient=config.end_upper_threshold,
            warmup_steps=config.gradient_filter_warmup_steps,
        )
        
        threshold_lower_scheduler = ThresholdScheduler(
            total_training_steps=num_training_steps,
            start_coefficient=config.gradient_filter_n_lower,
            end_coefficient=config.end_lower_threshold,
            warmup_steps=config.gradient_filter_warmup_steps,
        )

    else:
        # Create a dummy gradient manager that does no filtering for consistent logging
        baseline_filter_config = GradientFilterConfig(enabled=False)
        grad_manager = TokenGradientManager(
            config=baseline_filter_config,
            device=device,
            rank=rank,
            world_size=world_size,
        )
    
    # Load checkpoint if resuming
    global_step = 0
    if config.resume_from_checkpoint:
        global_step, _ = load_checkpoint(
            config.resume_from_checkpoint,
            model,
            optimizer,
            scheduler,
            device,
            rank,
            grad_manager,
            weights_only=config.resume_weights_only,
            weights_and_filter_only=config.resume_weights_and_filter_only
        )
        if is_main_process(rank):
            if config.resume_weights_only:
                print(f"Loaded weights only. Starting fresh training from step 0")
            elif config.resume_weights_and_filter_only:
                print(f"Loaded weights and gradient filter. Starting fresh training from step 0")
            else:
                print(f"Resuming training from step {global_step}")
    
    # Mixed precision
    scaler = torch.amp.GradScaler("cuda") if config.mixed_precision == "fp16" else None
    autocast_dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16
    
    # Training loop
    model.train()
    total_loss = 0.0
    start_time = time.time()
    last_log_time = start_time
    last_log_step = 0
    epoch_counter = 0  # Track how many times we've cycled through the data
    
    if is_main_process(rank):
        print("Starting training...")
    
    while global_step < num_training_steps:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch_counter)
        
        for step, batch in enumerate(train_loader):
            # Move batch to device with non-blocking transfer
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            
            # Extract and expand immunity mask (batch-level to token-level)
            immunity_mask_batch = batch.get("immunity_mask", None)
            if immunity_mask_batch is not None:
                immunity_mask_batch = immunity_mask_batch.to(device, non_blocking=True)
                # Expand from [batch] to [batch, seq_len]
                immunity_mask_tokens = immunity_mask_batch.unsqueeze(1).expand_as(attention_mask)
            else:
                immunity_mask_tokens = None
            
            # Get model reference (handle DDP)
            base_model = model.module if hasattr(model, "module") else model
            
            # Gradient filtering path: Probe → Mask → Real Forward → Backward
            if grad_manager is not None and config.gradient_filter_enabled:
                # Forward pass to get embeddings for gradient computation
                with torch.amp.autocast("cuda", dtype=autocast_dtype):
                    probe_outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        output_embeddings=True,
                    )
                    probe_embeddings = probe_outputs["embeddings"]  # [batch, seq, hidden]
                    probe_logits = probe_outputs["logits"]  # [batch, seq, vocab]
                    
                    # Compute probe loss (same logic as masked loss but without filtering)
                    probe_loss = grad_manager.compute_masked_loss(
                        logits=probe_logits,
                        labels=labels,
                        filter_mask=torch.zeros_like(attention_mask, dtype=torch.bool),  # No masking for probe
                        vocab_size=base_model.config.vocab_size,
                        gradient_accumulation_steps=config.gradient_accumulation_steps,
                    )
                
                # Compute embedding gradients WITHOUT retain_graph (self-contained)
                if scaler is not None:
                    # Scale the probe loss for mixed precision
                    scaled_probe_loss = scaler.scale(probe_loss)
                    (embedding_grads,) = torch.autograd.grad(
                        scaled_probe_loss,
                        probe_embeddings,
                        retain_graph=False,
                        create_graph=False,
                    )
                    # Manually unscale gradients before computing norms
                    embedding_grads = embedding_grads / scaler.get_scale()
                else:
                    (embedding_grads,) = torch.autograd.grad(
                        probe_loss,
                        probe_embeddings,
                        retain_graph=False,
                        create_graph=False,
                    )
                
                # Compute token-level gradient norms
                grad_norms = torch.norm(embedding_grads, dim=-1)  # [batch, seq]
                
                # compute the current thresholds from the schedulers
                n_upper = threshold_upper_scheduler.cosine_schedule(global_step)
                n_lower = threshold_lower_scheduler.cosine_schedule(global_step)
                
                # Compute filter mask based on Z-score thresholds (respecting immunity)
                filter_mask = grad_manager.compute_mask(grad_norms, attention_mask, n_upper, n_lower, immunity_mask=immunity_mask_tokens)
                
                # Forward pass again to get fresh computation graph
                with torch.amp.autocast("cuda", dtype=autocast_dtype):
                    real_outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        output_embeddings=False,  # Don't need embeddings for real pass
                    )
                    real_logits = real_outputs["logits"]
                    
                    # Compute masked loss with filter_mask applied
                    masked_loss = grad_manager.compute_masked_loss(
                        logits=real_logits,
                        labels=labels,
                        filter_mask=filter_mask,
                        vocab_size=base_model.config.vocab_size,
                        gradient_accumulation_steps=config.gradient_accumulation_steps,
                    )
                
                # Standard backward on fresh graph
                if scaler is not None:
                    scaler.scale(masked_loss).backward()
                else:
                    masked_loss.backward()
                
                loss = masked_loss  # Use masked loss for logging
                
            else:
                # Single forward pass
                with torch.amp.autocast("cuda", dtype=autocast_dtype):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        output_embeddings=False,
                    )
                    
                    # Use compute_masked_loss if grad_manager exists (for consistency)
                    if grad_manager is not None:
                        logits = outputs["logits"]
                        loss = grad_manager.compute_masked_loss(
                            logits=logits,
                            labels=labels,
                            filter_mask=torch.zeros_like(attention_mask, dtype=torch.bool),  # No masking
                            vocab_size=base_model.config.vocab_size,
                            gradient_accumulation_steps=config.gradient_accumulation_steps,
                        )
                    else:
                        # Standard loss computation when gradient filtering is completely disabled
                        loss = outputs["loss"] / config.gradient_accumulation_steps
                
                # Standard single-pass backward
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            
            # Accumulate UNSCALED loss for logging
            total_loss += loss.item() * config.gradient_accumulation_steps
            
            # Gradient accumulation
            if (step + 1) % config.gradient_accumulation_steps == 0:
                # Unscale gradients before clipping (only once, after all backwards)
                if scaler is not None:
                    scaler.unscale_(optimizer)
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                
                # Optimizer step
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                
                # Update gradient filter statistics at accumulation boundary
                if grad_manager is not None and config.gradient_filter_enabled:
                    is_accum_boundary = ((step + 1) % config.gradient_accumulation_steps == 0)
                    grad_manager.update_statistics(is_accumulation_boundary=is_accum_boundary)
                
                global_step += 1
                
                # Logging
                if global_step % config.logging_steps == 0 and is_main_process(rank):
                    avg_loss = total_loss / (config.logging_steps * config.gradient_accumulation_steps)
                    lr = scheduler.get_last_lr()[0]
                    
                    # Calculate speed metrics
                    current_time = time.time()
                    
                    # Instantaneous throughput (since last log)
                    time_since_last_log = current_time - last_log_time
                    steps_since_last_log = global_step - last_log_step
                    steps_per_sec = steps_since_last_log / time_since_last_log if time_since_last_log > 0 else 0
                    samples_since_last_log = steps_since_last_log * config.gradient_accumulation_steps * config.per_device_batch_size * world_size
                    samples_per_sec = samples_since_last_log / time_since_last_log if time_since_last_log > 0 else 0
                    ms_per_step = (time_since_last_log / steps_since_last_log * 1000) if steps_since_last_log > 0 else 0
                    
                    # Update last log tracking
                    last_log_time = current_time
                    last_log_step = global_step
                    
                    print(f"Step {global_step}/{num_training_steps} | Loss: {avg_loss:.4f} | LR: {lr:.2e} | "
                          f"{ms_per_step:.1f}ms/step | {samples_per_sec:.1f} samples/s")
                    
                    if config.wandb_enabled:
                        log_dict = {
                            "train/loss": avg_loss,
                            "train/learning_rate": lr,
                            "train/global_step": global_step,
                            "speed/steps_per_sec": steps_per_sec,
                            "speed/samples_per_sec": samples_per_sec,
                            "speed/ms_per_step": ms_per_step,
                        }
                        
                        # Add gradient filter metrics
                        if grad_manager is not None and config.gradient_filter_enabled:
                            grad_metrics = grad_manager.get_metrics()
                            log_dict.update({
                                "gradient_filter/tokens_masked_ratio": grad_metrics["tokens_masked_ratio"],
                                "gradient_filter/mean_grad_norm": grad_metrics["mean_grad_norm"],
                                "gradient_filter/std_grad_norm": grad_metrics["std_grad_norm"],
                                "gradient_filter/upper_threshold": grad_metrics["upper_threshold"],
                                "gradient_filter/lower_threshold": grad_metrics["lower_threshold"],
                            })
                        
                        wandb.log(log_dict, step=global_step)
                    
                    total_loss = 0.0
                
                # Evaluation
                if global_step % config.eval_steps == 0 and is_main_process(rank):
                    eval_loss, eval_perplexity = evaluate(model, val_loader, device, config, rank)
                    print(f"Validation at step {global_step}: Loss = {eval_loss:.4f}, Perplexity = {eval_perplexity:.2f}")
                    
                    if config.wandb_enabled:
                        wandb.log({
                            "eval/loss": eval_loss,
                            "eval/perplexity": eval_perplexity,
                        }, step=global_step)
                
                # Save checkpoint
                if config.save_steps is not None and global_step % config.save_steps == 0:
                    save_checkpoint(model, optimizer, scheduler, global_step, config, rank, grad_manager)
                
                # Check max steps
                if global_step >= num_training_steps:
                    break
        
        # Increment epoch counter when we finish a pass through the data
        epoch_counter += 1
        
        # Break out of while loop if we've reached target steps
        if global_step >= num_training_steps:
            break
    
    # Final save
    save_checkpoint(model, optimizer, scheduler, global_step, config, rank, grad_manager)
    
    if config.wandb_enabled and is_main_process(rank):
        
        wandb.finish()
    
    if world_size > 1:
        dist.destroy_process_group()
    
    if is_main_process(rank):
        print("Training complete!")


def _enable_flash_attention(model):
    """Enable flash attention for the model."""

    # Monkey-patch the attention forward
    for layer in model.model.layers:
        layer.self_attn._use_flash_attention = True
        layer.self_attn._flash_attn_func = flash_attn_func
    print("Flash attention enabled")



def main():
    parser = argparse.ArgumentParser(description="Train Qwen3 model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.json",
        help="Path to training config JSON",
    )
    parser.add_argument(
        "--download_data",
        action="store_true",
        help="Download and tokenize dataset before training",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="pile",
        help="Dataset to download (pile, wikitext, etc.)",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Number of shards to download (for Pile dataset)",
    )
    parser.add_argument(
        "--tokenize_workers",
        type=int,
        default=None,
        help="Number of parallel workers for tokenization",
    )
    args = parser.parse_args()
    
    config = TrainConfig.from_json(args.config)
    
    # Download and tokenize data if requested
    if args.download_data:
        raise NotImplementedError("Please download the data manually by running the download_and_tokenize.py script, as this functionality has been moved to a separate script.")
    
    train(config)


if __name__ == "__main__":
    main()
