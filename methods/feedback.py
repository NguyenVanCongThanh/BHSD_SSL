"""Shared optimizer loop for dual-decoder feedback methods."""
from contextlib import nullcontext
import logging
from typing import Dict, List

import torch

from core.constants import DEFAULT_CLIP_NORM
from methods.base_method import BaseMethod
from training.gradient_handler import check_gradients_finite
from utils.checkpoint import get_raw_model


class FeedbackMethod(BaseMethod):
    """Subclasses yield one loss and detached metrics per feedback pass."""

    @staticmethod
    def _mean_logs(steps) -> Dict[str, float]:
        n = float(len(steps))
        keys = list(steps[0][1].keys())
        tensor_keys: List[str] = []
        tensor_means: List[torch.Tensor] = []
        result: Dict[str, float] = {}
        for key in keys:
            vals = [log[key] for _, log in steps]
            if isinstance(vals[0], torch.Tensor):
                tensor_keys.append(key)
                tensor_means.append(torch.stack([v.float() for v in vals]).mean())
            else:
                result[key] = float(sum(vals) / n)
        if tensor_means:
            synced = torch.stack(tensor_means).detach().cpu().tolist()
            for key, val in zip(tensor_keys, synced):
                result[key] = float(val)
        return result

    def _optimize_batch_accumulated(self, sampled_batch, iter_num, mim_mask=None):
        """
        Accumulate gradients across all feedback passes and apply a single optimizer step
        and single DDP gradient sync per iteration (aligned with momentum=0.99 & Poly LR).
        """
        clip_norm_cfg = getattr(self.cfg.method, 'clip_norm', None)
        clip_norm = DEFAULT_CLIP_NORM if clip_norm_cfg is None else float(clip_norm_cfg)

        self.optimizer.zero_grad(set_to_none=True)
        steps = []
        generator = self._feedback_steps(sampled_batch, iter_num, mim_mask)

        for step_idx in range(self.feedback_steps):
            is_last = (step_idx == self.feedback_steps - 1)
            sync_ctx = (
                self.model.no_sync()
                if (self.is_ddp and not is_last and hasattr(self.model, 'no_sync'))
                else nullcontext()
            )
            with sync_ctx:
                with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                    loss, logs = next(generator)
                loss_finite = torch.isfinite(loss.detach()).to(dtype=torch.int32)
                if self.is_ddp:
                    torch.distributed.all_reduce(loss_finite, op=torch.distributed.ReduceOp.MIN)
                if not loss_finite.item():
                    self.optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError(f'Invalid training loss at iteration {iter_num}')

                scaled_loss = loss / float(self.feedback_steps)
                if self.use_amp and self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                steps.append((loss.detach(), logs))

        if self.use_amp and self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            scale_before = self.scaler.get_scale()
            if not check_gradients_finite([self.optimizer], self.device, is_ddp=self.is_ddp):
                new_scale = scale_before * self.scaler.get_backoff_factor()
                self.scaler.update(new_scale=new_scale)
                logging.warning(
                    '[AMP] Iteration %d: Nonfinite gradient overflow detected across feedback passes; '
                    'optimizer step skipped, scale adjusted from %.1f to %.1f',
                    iter_num, scale_before, new_scale,
                )
                if new_scale < 1e-4:
                    raise FloatingPointError(f'GradScaler scale underflow at iteration {iter_num}: model or loss diverged')
            else:
                torch.nn.utils.clip_grad_norm_(get_raw_model(self.model).parameters(), max_norm=clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.after_optimizer_step(iter_num)
                if hasattr(self, 'successful_updates'):
                    self.successful_updates += 1
        else:
            torch.nn.utils.clip_grad_norm_(get_raw_model(self.model).parameters(), max_norm=clip_norm)
            if not check_gradients_finite([self.optimizer], self.device, is_ddp=self.is_ddp):
                raise FloatingPointError(f'Nonfinite gradients at iteration {iter_num}')
            self.optimizer.step()
            self.after_optimizer_step(iter_num)
            if hasattr(self, 'successful_updates'):
                self.successful_updates += 1

        mean_loss = sum(l for l, _ in steps) / len(steps)
        return mean_loss, self._mean_logs(steps)

    def optimize_batch(self, sampled_batch, iter_num, mim_mask=None, step_fn=None):
        """Run feedback passes with either sequential per-step updates or single accumulated update."""
        if step_fn is not None and step_fn != self.train_step:
            return super().optimize_batch(sampled_batch, iter_num, mim_mask, step_fn)
        if self.feedback_update_mode == 'accumulate':
            return self._optimize_batch_accumulated(sampled_batch, iter_num, mim_mask)

        steps = []
        generator = self._feedback_steps(sampled_batch, iter_num, mim_mask)
        while True:
            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                try:
                    loss, logs = next(generator)
                except StopIteration:
                    break
            self.apply_gradients(loss, iter_num)
            steps.append((loss.detach(), logs))
        return steps[-1][0], self._mean_logs(steps)
