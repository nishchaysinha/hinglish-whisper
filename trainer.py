"""Trainer class for Whisper fine-tuning."""

import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
from accelerate import Accelerator
from jiwer import wer

from config import TrainingConfig
from dataset import BalancedMultiLangShrutilipi
from augmentation import PhoneCallAugment
from collator import WhisperCallCollator
from utils import set_seed


def decode_batch(processor: WhisperProcessor, pred_ids: torch.Tensor, lang: Optional[str] = None) -> List[str]:
    """
    Decode batch of predicted token IDs to text.
    
    Args:
        processor: Whisper processor containing tokenizer
        pred_ids: Predicted token IDs [B, T]
        lang: Optional language (not used, kept for compatibility)
        
    Returns:
        List of decoded text strings
    """
    return processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)


class WhisperTrainer:
    """Trainer for fine-tuning Whisper on multilingual data."""
    
    def __init__(self, config: TrainingConfig, resume_from: str = None):
        self.config = config
        self.resume_from = resume_from
        
        # Setup
        os.makedirs(config.output_dir, exist_ok=True)
        config.save(os.path.join(config.output_dir, "config.json"))
        set_seed(config.seed)
        
        # Initialize accelerator (manual gradient accumulation for checkpointing compatibility)
        self.accelerator = Accelerator(mixed_precision="fp16")
        self.device = self.accelerator.device
        
        # Load model and processor
        if resume_from:
            print(f"📂 Resuming from checkpoint: {resume_from}")
            self.processor = WhisperProcessor.from_pretrained(resume_from)
            self.model = WhisperForConditionalGeneration.from_pretrained(resume_from)
        else:
            self.processor = WhisperProcessor.from_pretrained(config.model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(config.model_name)
        
        # Important for fine-tuning stability and VRAM
        self.model.config.use_cache = False
        
        # Add dropout for regularization (prevents overfitting/hallucination)
        self.model.config.dropout = 0.1
        self.model.config.attention_dropout = 0.1
        
        # Note: gradient_checkpointing disabled due to conflicts with FP16 mixed precision
        # If you need it for VRAM, use smaller batch size instead
        
        # Setup datasets and loaders
        self._setup_data()
        
        # Setup optimizer and scheduler
        self._setup_training()
        
        # Training state
        self.step = 0
        self.running_loss = 0.0
        
        # Resume training state if checkpoint provided
        if resume_from:
            self._load_training_state(resume_from)
        
    def _setup_data(self):
        """Setup datasets and data loaders."""
        # Training dataset
        self.train_ds = BalancedMultiLangShrutilipi(
            dataset_name=self.config.dataset_name,
            languages=self.config.languages,
            split=self.config.train_split,
            streaming=self.config.streaming,
            max_hours_per_lang=self.config.max_hours_per_lang,
            shuffle_buffer=self.config.shuffle_buffer,
            seed=self.config.seed,
            transliterate=self.config.transliterate,
        )
        
        # Evaluation dataset (smaller subset)
        self.eval_ds = BalancedMultiLangShrutilipi(
            dataset_name=self.config.dataset_name,
            languages=self.config.languages,
            split=self.config.train_split if self.config.eval_split == "validation" else self.config.eval_split,
            streaming=self.config.streaming,
            max_hours_per_lang=1.0 if self.config.max_hours_per_lang is None else min(1.0, self.config.max_hours_per_lang),
            shuffle_buffer=self.config.shuffle_buffer,
            seed=self.config.seed + 1,
            transliterate=self.config.transliterate,
        )
        
        # Augmentation and collator
        augment = PhoneCallAugment(
            p_clean=self.config.aug_p_clean,
            p_light_noise=self.config.aug_p_light_noise,
            p_phone_call=self.config.aug_p_phone_call,
            p_heavy_noise=self.config.aug_p_heavy_noise,
            seed=self.config.seed
        )
        collator = WhisperCallCollator(
            processor=self.processor,
            augment=augment,
            max_audio_seconds=self.config.max_audio_seconds,
            max_label_len=self.config.max_label_len,
        )
        
        # Data loaders with background prefetching
        # num_workers>0 enables background data loading while GPU trains
        # prefetch_factor controls how many batches to prepare ahead
        self.train_loader = DataLoader(
            self.train_ds,
            batch_size=self.config.batch_size,
            num_workers=2,           # Background workers for data loading
            prefetch_factor=4,       # Prefetch 4 batches per worker
            collate_fn=collator,
            pin_memory=True,
            persistent_workers=True, # Keep workers alive between epochs
        )
        self.eval_loader = DataLoader(
            self.eval_ds,
            batch_size=self.config.batch_size,
            num_workers=1,
            prefetch_factor=2,
            collate_fn=collator,
            pin_memory=True,
            persistent_workers=True,
        )
        
    def _setup_training(self):
        """Setup optimizer, scheduler, and prepare with accelerator."""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay
        )
        
        # Scheduler steps = total optimizer steps (after accumulation)
        self.lr_scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=self.config.max_steps,
        )
        
        # Prepare everything with accelerator
        self.model, self.optimizer, self.train_loader, self.eval_loader, self.lr_scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.eval_loader, self.lr_scheduler
        )
        
    def evaluate(self, max_eval_batches: int = 50) -> Dict[str, float]:
        """
        Run evaluation on validation set.
        
        Args:
            max_eval_batches: Maximum number of batches to evaluate
            
        Returns:
            Dictionary with eval_loss and eval_wer
        """
        self.model.eval()
        losses = []
        wers = []
        
        it = iter(self.eval_loader)
        
        with torch.no_grad():
            for _ in range(max_eval_batches):
                try:
                    batch = next(it)
                except StopIteration:
                    break
                    
                out = self.model(input_features=batch["input_features"], labels=batch["labels"])
                loss = self.accelerator.gather(out.loss.detach()).mean().item()
                losses.append(loss)
                
                # Greedy decode small subset for WER (with anti-repetition)
                gen_ids = self.model.generate(
                    batch["input_features"],
                    max_new_tokens=128,
                    do_sample=False,
                    repetition_penalty=1.3,
                    no_repeat_ngram_size=3,
                )
                gen_ids = self.accelerator.gather(gen_ids)
                labels = self.accelerator.gather(batch["labels"])
                
                # Replace -100 with pad for decoding references
                labels_for_decode = labels.clone()
                labels_for_decode[labels_for_decode == -100] = self.processor.tokenizer.pad_token_id
                
                preds = decode_batch(self.processor, gen_ids)
                refs = self.processor.tokenizer.batch_decode(labels_for_decode, skip_special_tokens=True)
                
                # Debug: show first example to verify both are in same script
                if len(wers) == 0:
                    print(f"  [debug] ref:  {refs[0][:80]}")
                    print(f"  [debug] pred: {preds[0][:80]}")
                
                # Compute WER
                for p, r in zip(preds, refs):
                    wers.append(wer(r.strip(), p.strip()))
        
        self.model.train()
        return {
            "eval_loss": float(np.mean(losses)) if losses else float("nan"),
            "eval_wer": float(np.mean(wers)) if wers else float("nan"),
        }
    
    def save_checkpoint(self, step: int):
        """Save model checkpoint with training state for resumption."""
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            save_path = os.path.join(self.config.output_dir, f"checkpoint-{step}")
            os.makedirs(save_path, exist_ok=True)
            
            # Save model and processor
            unwrapped = self.accelerator.unwrap_model(self.model)
            unwrapped.save_pretrained(save_path, safe_serialization=True)
            self.processor.save_pretrained(save_path)
            
            # Save training state (optimizer, scheduler, step)
            training_state = {
                "step": self.step,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.lr_scheduler.state_dict(),
            }
            torch.save(training_state, os.path.join(save_path, "training_state.pt"))
            
            print(f"[save] {save_path} (step {step})")
    
    def _load_training_state(self, checkpoint_path: str):
        """Load training state from checkpoint."""
        state_path = os.path.join(checkpoint_path, "training_state.pt")
        if os.path.exists(state_path):
            training_state = torch.load(state_path, map_location=self.device)
            self.step = training_state["step"]
            self.optimizer.load_state_dict(training_state["optimizer_state_dict"])
            self.lr_scheduler.load_state_dict(training_state["scheduler_state_dict"])
            print(f"✅ Resumed training from step {self.step}")
        else:
            print(f"⚠️  No training state found at {state_path}, starting from step 0")
    
    def train(self):
        """Run the training loop."""
        self.model.train()
        t0 = time.time()
        
        train_iter = iter(self.train_loader)
        grad_accum = self.config.grad_accum
        
        # Track for logging
        accum_loss = 0.0
        accum_count = 0
        micro_step = 0  # counts batches within accumulation
        
        while self.step < self.config.max_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                # Reset iterator if exhausted
                train_iter = iter(self.train_loader)
                batch = next(train_iter)
            
            # Forward pass
            out = self.model(input_features=batch["input_features"], labels=batch["labels"])
            loss = out.loss / grad_accum  # Scale loss for accumulation
            
            # Backward pass
            self.accelerator.backward(loss)
            
            # Track loss for logging (use unscaled loss)
            accum_loss += loss.detach().item() * grad_accum
            accum_count += 1
            micro_step += 1
            
            # Optimizer step after accumulating gradients
            if micro_step >= grad_accum:
                self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()
                self.step += 1
                micro_step = 0
                
                # Logging
                if self.step % self.config.log_every == 0 and self.accelerator.is_main_process:
                    dt = time.time() - t0
                    avg_loss = accum_loss / accum_count if accum_count > 0 else 0
                    accum_loss = 0.0
                    accum_count = 0
                    lr = self.lr_scheduler.get_last_lr()[0]
                    print(f"[step {self.step}/{self.config.max_steps}] loss={avg_loss:.4f} lr={lr:.2e} dt={dt:.1f}s")
                    t0 = time.time()
                
                # Evaluation
                if self.step % self.config.eval_every == 0 and self.accelerator.is_main_process:
                    metrics = self.evaluate()
                    print(f"[eval @ step {self.step}] loss={metrics['eval_loss']:.4f} wer={metrics['eval_wer']:.4f}")
                
                # Checkpointing
                if self.step % self.config.save_every == 0:
                    self.save_checkpoint(self.step)
                
                if self.step >= self.config.max_steps:
                    break
        
        # Save final checkpoint
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            final_path = os.path.join(self.config.output_dir, "final")
            os.makedirs(final_path, exist_ok=True)
            unwrapped = self.accelerator.unwrap_model(self.model)
            unwrapped.save_pretrained(final_path, safe_serialization=True)
            self.processor.save_pretrained(final_path)
            print(f"[done] saved to {final_path}")
