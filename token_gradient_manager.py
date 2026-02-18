"""
Token Gradient Filter System

Implements gradient-based token filtering using sliding window statistics.
Identifies and masks outlier tokens based on Z-score thresholding.
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
import torch.distributed as dist


@dataclass
class GradientFilterConfig:
    """Configuration for gradient-based token filtering."""
    enabled: bool = False
    window_size: int = 100  # Number of steps to maintain in sliding window
    n_upper: float = 3.0     # Upper Z-score threshold (mask if z > n_upper)
    n_lower: float = 3.0     # Lower Z-score threshold (mask if z < -n_lower)
    warmup_steps: int = 50   # Steps before filtering begins (populate window)
    min_window_size: int = 10  # Minimum window size before applying filtering
    sync_distributed: bool = True  # Synchronize stats across GPUs
    log_every_n_steps: int = 10   # Log filtering metrics frequency


class TokenGradientManager:
    """
    Manages token-level gradient filtering using sliding window statistics.
    
    Workflow:
    1. probe_backward()    - First backward to compute token gradients
    2. compute_mask()      - Apply Z-score filtering to mask outliers
    3. masked_backward()   - Second backward with masked loss
    4. update_statistics() - Update sliding window after optimizer step
    
    The manager maintains a sliding window of gradient norm statistics and uses
    Z-score thresholding to identify outlier tokens that should be excluded from
    the loss calculation.
    """
    
    VERSION = "1.0.0"
    
    def __init__(
        self,
        config: GradientFilterConfig,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
    ):
        """
        Initialize the Token Gradient Manager.
        
        Args:
            config: Configuration for gradient filtering
            device: Device to run computations on
            rank: Process rank for distributed training
            world_size: Total number of processes in distributed training
        """
        self.config = config
        self.device = device
        self.rank = rank
        self.world_size = world_size
        
        # Sliding window storage (each entry = list of minibatch means for one step)
        # Window contains window_size steps, each with gradient_accumulation_steps values
        self.window: deque = deque(maxlen=config.window_size)
        
        # Welford statistics for numerically stable mean/variance
        # Computed over ALL values in window (window_size * gradient_accumulation_steps)
        self.count: int = 0
        self.mean: float = 0.0
        self.M2: float = 0.0  # Sum of squared differences from mean
        
        # Temporary accumulators (for gradient accumulation within a step)
        # current_step_minibatch_means stores ONE mean per minibatch
        self.current_step_minibatch_means: List[float] = []
        self.current_step_masks: List[torch.Tensor] = []
        
        # Step tracking
        self.global_step: int = 0
        self.warmup_complete: bool = False
        
        # Metrics for logging
        self.metrics: Dict[str, float] = {
            "tokens_masked_ratio": 0.0,
            "mean_grad_norm": 0.0,
            "std_grad_norm": 0.0,
            "upper_threshold": 0.0,
            "lower_threshold": 0.0,
        }
        
        if self.rank == 0:
            print(f"TokenGradientManager initialized: window_size={config.window_size}, "
                  f"n_upper={config.n_upper}, n_lower={config.n_lower}, "
                  f"warmup_steps={config.warmup_steps}")
    
    def compute_mask(
        self,
        grad_norms: torch.Tensor,
        attention_mask: torch.Tensor,
        n_upper: float,
        n_lower: float,
        immunity_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute binary mask for token filtering based on Z-scores.
        
        Tokens are masked if their gradient norm is more than n_upper standard
        deviations above the mean OR more than n_lower standard deviations below
        the mean, based on the sliding window statistics.
        
        Args:
            grad_norms: Token gradient norms [batch, seq_len]
            attention_mask: Original attention mask [batch, seq_len]
            n_upper: Upper Z-score threshold
            n_lower: Lower Z-score threshold
            immunity_mask: Optional mask for immune tokens [batch, seq_len] (True = immune from masking)
        Returns:
            filter_mask: Binary mask (1 = MASKED/outlier, 0 = keep) [batch, seq_len]
        """
        # Don't filter during warmup or if window too small
        if not self.warmup_complete or len(self.window) < self.config.min_window_size:
            # Return zero mask (no tokens masked)
            filter_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
            # Compute the minibatch mean from ALL valid tokens (before filtering)
            valid_norms = grad_norms[attention_mask.bool()]
            if valid_norms.numel() > 0:
                minibatch_mean = valid_norms.mean().item()
                self.current_step_minibatch_means.append(minibatch_mean)
            
            return filter_mask
        
        # Compute standard deviation
        std_dev = math.sqrt(self.M2 / self.count) if self.count > 1 else 0.0
        
        # Handle edge case: no variance
        if std_dev < 1e-8:
            filter_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
            # Compute the minibatch mean from ALL valid tokens (before filtering)
    
            valid_norms = grad_norms[attention_mask.bool()]
            if valid_norms.numel() > 0:
                minibatch_mean = valid_norms.mean().item()
                self.current_step_minibatch_means.append(minibatch_mean)
            return filter_mask
        
        # Compute Z-scores
        z_scores = (grad_norms - self.mean) / std_dev
        
        # Apply thresholds: mask if |z| > threshold
        upper_outliers = z_scores > n_upper
        lower_outliers = z_scores < -n_lower
        
        # Combine masks: outlier OR padding
        filter_mask = (upper_outliers | lower_outliers) & attention_mask.bool()
        
        # Apply immunity mask: immune tokens are never masked
        if immunity_mask is not None:
            filter_mask = filter_mask & ~immunity_mask.bool()

        # Compute the minibatch mean from ALL valid tokens (before filtering)
        valid_norms = grad_norms[attention_mask.bool()]
        if valid_norms.numel() > 0:
            minibatch_mean = valid_norms.mean().item()
            self.current_step_minibatch_means.append(minibatch_mean)
        
        # Store mask for metrics
        self.current_step_masks.append(filter_mask.detach())
        
        # Update metrics
        total_valid_tokens = attention_mask.bool().sum().item()
        masked_tokens = filter_mask.sum().item()
        self.metrics["tokens_masked_ratio"] = masked_tokens / max(total_valid_tokens, 1)
        self.metrics["mean_grad_norm"] = self.mean
        self.metrics["std_grad_norm"] = std_dev
        self.metrics["upper_threshold"] = self.mean + n_upper* std_dev
        self.metrics["lower_threshold"] = self.mean - n_lower * std_dev
        
        return filter_mask
    
    def compute_masked_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        filter_mask: torch.Tensor,
        vocab_size: int,
        gradient_accumulation_steps: int = 1,
    ) -> torch.Tensor:
        """
        Compute loss with outlier tokens masked, without calling backward.
        
        This is the pure loss computation that can be used with external backward calls.
        Use this when you want to call backward yourself (e.g., with torch.autograd.grad).
        
        Args:
            logits: Model logits [batch, seq_len, vocab_size]
            labels: Ground truth labels [batch, seq_len]
            filter_mask: Mask from compute_mask() [batch, seq_len]
            vocab_size: Size of vocabulary
            gradient_accumulation_steps: Number of gradient accumulation steps
        
        Returns:
            masked_loss: Loss with filtered tokens excluded (scaled by grad_accum_steps)
        """
        batch_size, seq_len = labels.shape
        
        # Shift for causal LM (predict next token)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_filter_mask = filter_mask[..., 1:].contiguous() if filter_mask.shape[-1] == seq_len else filter_mask
        
        # Compute per-token loss
        loss_per_token = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction='none',
        )
        loss_per_token = loss_per_token.view(batch_size, seq_len - 1)
        
        # Create combined mask: exclude padding AND filtered tokens
        # Original labels == -100 for padding
        valid_mask = (shift_labels != -100) & (~shift_filter_mask)
        
        # Apply mask to loss
        masked_loss = (loss_per_token * valid_mask.float()).sum()
        
        # Normalize by number of valid tokens
        num_valid_tokens = valid_mask.sum()
        
        # Edge case: all tokens masked
        if num_valid_tokens == 0:
            if self.rank == 0:
                print("WARNING: All tokens masked! Using unfiltered loss.")
            # Fallback to standard loss calculation
            masked_loss = F.cross_entropy(
                shift_logits.view(-1, vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        else:
            masked_loss = masked_loss / num_valid_tokens
        
        # Scale for gradient accumulation to match train.py scaling
        masked_loss = masked_loss / gradient_accumulation_steps
        
        return masked_loss
    
    def update_statistics(self, is_accumulation_boundary: bool):
        """
        Update sliding window statistics after optimizer step.
        
        Window stores gradient_accumulation_steps minibatch means per step.
        Statistics are computed over all values in window:
        window_size * gradient_accumulation_steps total values.
        
        This should be called after each micro-batch, but only updates the window
        at gradient accumulation boundaries (after optimizer.step()).
        
        Args:
            is_accumulation_boundary: True if this is the last micro-batch
                                    in gradient accumulation cycle
        """
        if not is_accumulation_boundary:
            return  # Wait until full accumulation cycle completes
        
        # At accumulation boundary: we have all minibatch means for this STEP
        if len(self.current_step_minibatch_means) == 0:
            # No valid tokens in this step, but still increment global_step
            self.global_step += 1
            if self.global_step >= self.config.warmup_steps:
                self.warmup_complete = True
            self.current_step_masks.clear()
            return
        
        # Synchronize minibatch means across GPUs (if distributed)
        step_minibatch_means = self.current_step_minibatch_means.copy()
        if self.config.sync_distributed and self.world_size > 1:
            # Average each minibatch mean across ranks
            for i in range(len(step_minibatch_means)):
                mean_tensor = torch.tensor([step_minibatch_means[i]], device=self.device)
                dist.all_reduce(mean_tensor, op=dist.ReduceOp.AVG)
                step_minibatch_means[i] = mean_tensor.item()
        
        # Add step's minibatch means to sliding window
        if len(self.window) == self.config.window_size:
            # Remove oldest step (which has gradient_accumulation_steps values)
            old_step_values = self.window.popleft()
            for old_value in old_step_values:
                self.count, self.mean, self.M2 = self._remove_from_welford(old_value)
        
        # Add new step to window and update Welford stats
        self.window.append(step_minibatch_means)
        for minibatch_mean in step_minibatch_means:
            self.count, self.mean, self.M2 = self._update_welford(minibatch_mean)
        
        # Update step counter
        self.global_step += 1
        if self.global_step >= self.config.warmup_steps:
            self.warmup_complete = True
        
        # Clear accumulators
        self.current_step_minibatch_means.clear()
        self.current_step_masks.clear()
        
        # Update metrics
        self.metrics["mean_grad_norm"] = self.mean
        std_dev = math.sqrt(self.M2 / self.count) if self.count > 1 else 0.0
        self.metrics["std_grad_norm"] = std_dev
        self.metrics["upper_threshold"] = self.mean + self.config.n_upper * std_dev
        self.metrics["lower_threshold"] = self.mean - self.config.n_lower * std_dev
    
    def _update_welford(self, new_value: float) -> Tuple[int, float, float]:
        """
        Add value to Welford statistics.
        
        Uses Welford's online algorithm for numerically stable variance computation.
        Each call adds ONE minibatch mean value.
        
        Args:
            new_value: New minibatch mean to add to statistics
        
        Returns:
            (count, mean, M2): Updated statistics
        """
        count = self.count + 1
        delta = new_value - self.mean
        mean = self.mean + delta / count
        delta2 = new_value - mean
        M2 = self.M2 + delta * delta2
        return count, mean, M2
    
    def _remove_from_welford(self, old_value: float) -> Tuple[int, float, float]:
        """
        Remove value from Welford statistics (for sliding window).
        Each call removes ONE minibatch mean value.
        
        Args:
            old_value: Old minibatch mean to remove from statistics
        
        Returns:
            (count, mean, M2): Updated statistics
        """
        if self.count <= 1:
            return 0, 0.0, 0.0
        
        count = self.count - 1
        delta = old_value - self.mean
        mean = (self.count * self.mean - old_value) / count
        M2 = self.M2 - delta * (old_value - mean)
        
        # Numerical stability: clamp M2 to non-negative
        M2 = max(0.0, M2)
        
        return count, mean, M2
    
    def state_dict(self) -> Dict:
        """
        Serialize manager state for checkpointing.
        
        Returns:
            Dictionary containing all state needed to resume training
        """
        return {
            "version": self.VERSION,
            "config": {
                "window_size": self.config.window_size,
                "n_upper": self.config.n_upper,
                "n_lower": self.config.n_lower,
                "warmup_steps": self.config.warmup_steps,
                "min_window_size": self.config.min_window_size,
            },
            "window": [list(step_values) for step_values in self.window],  # Convert deque of lists to nested list
            "welford": {
                "count": self.count,
                "mean": self.mean,
                "M2": self.M2,
            },
            "step_tracking": {
                "global_step": self.global_step,
                "warmup_complete": self.warmup_complete,
            },
            "metrics": self.metrics,
        }
    
    def load_state_dict(self, state: Dict):
        """
        Restore from checkpoint.
        
        Args:
            state: Dictionary from state_dict()
        """
        # Check version compatibility
        if "version" in state and state["version"] != self.VERSION:
            if self.rank == 0:
                print(f"WARNING: Loading checkpoint from version {state['version']}, "
                      f"current version is {self.VERSION}. May cause issues.")
        
        # Validate window size matches config
        window_data = state.get("window", [])
        if len(window_data) > self.config.window_size:
            if self.rank == 0:
                print(f"WARNING: Checkpoint window size ({len(window_data)}) > "
                      f"current config ({self.config.window_size}). Truncating.")
            window_data = window_data[-self.config.window_size:]
        
        # Restore window (convert nested lists back to deque of lists)
        self.window = deque(
            [step_values for step_values in window_data],
            maxlen=self.config.window_size
        )
        
        # Restore Welford statistics
        welford = state.get("welford", {})
        self.count = welford.get("count", 0)
        self.mean = welford.get("mean", 0.0)
        self.M2 = welford.get("M2", 0.0)
        
        # Restore step tracking
        tracking = state.get("step_tracking", {})
        self.global_step = tracking.get("global_step", 0)
        self.warmup_complete = tracking.get("warmup_complete", False)
        
        # Restore metrics
        self.metrics = state.get("metrics", self.metrics)
        
        if self.rank == 0:
            print(f"Loaded TokenGradientManager state: step={self.global_step}, "
                  f"window_size={len(self.window)}, mean={self.mean:.6f}, "
                  f"std={math.sqrt(self.M2 / self.count) if self.count > 1 else 0:.6f}")
    
    def get_metrics(self) -> Dict[str, float]:
        """
        Return current filtering metrics for logging.
        
        Returns:
            Dictionary of metrics with current values
        """
        return self.metrics.copy()
    
    def reset(self):
        """Reset all statistics (useful for testing)."""
        self.window.clear()
        self.count = 0
        self.mean = 0.0
        self.M2 = 0.0
        self.current_step_minibatch_means.clear()
        self.current_step_masks.clear()
        self.global_step = 0
        self.warmup_complete = False
        self.metrics = {
            "tokens_masked_ratio": 0.0,
            "mean_grad_norm": 0.0,
            "std_grad_norm": 0.0,
            "upper_threshold": 0.0,
            "lower_threshold": 0.0,
        }


class ThresholdScheduler:
    """
    Scheduler for dynamic adjustment of Z-score thresholds during training.
    
    This can be used to gradually tighten or relax filtering criteria based on
    training progress, allowing for more aggressive filtering as the model learns.
    """
    
    def __init__(
        self,
        total_training_steps: int,
        warmup_steps: int = 0,
        start_coefficient: float = 5.0,
        end_coefficient: float = 1.0
    ):
        """
        Initialize the Threshold Scheduler.
        Args:
            total_training_steps: Total number of training steps (for scheduling)
            start_coefficient: Initial coefficient value at the start of training
            end_coefficient: Final coefficient value at the end of training
            warmup_steps: Number of warmup steps before applying the schedule
        """
        self.start_coefficient = start_coefficient
        self.total_scheduler_steps = total_training_steps
        self.warmup_steps = warmup_steps
        self.end_coefficient = end_coefficient
    
    def cosine_schedule(self, current_step: int) -> float:
        """
        Compute cosine schedule coefficient for current step.
        Coefficient transitions smoothly from start_coefficient to end_coefficient over total_scheduler_steps.
        Args:
            current_step: Current global training step
        Returns:
            Cosine schedule coefficient for current step
        """
        if current_step < self.warmup_steps:
            return self.start_coefficient
        progress = min((current_step - self.warmup_steps) / (self.total_scheduler_steps - self.warmup_steps), 1.0)
        cosine_coeff = 0.5 * (1 + math.cos(math.pi * progress))
        return cosine_coeff * (self.start_coefficient - self.end_coefficient) + self.end_coefficient