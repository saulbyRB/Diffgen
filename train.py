# diffgen/train.py

"""
Training script for a diffusion model.
"""

import os
import tensorflow as tf
import torch
from torch.utils import tensorboard


from .samplers.base import BaseSampler
from .score_models import UNet, EMA


def train(
    score_model: UNet,
    train_loader,
    eval_loader,
    optimizer,
    scaler,
    ema: EMA,
    diffusion_process,
    sampling_fn,
    save_checkpoint,
    save_samples,
    writer,
    device,
    initial_step: int = 0,
    num_steps: int = 1000,
    log_freq: int = 100,
    eval_freq: int = 500,
    snapshot_freq: int = 1000,
    sampling_freq: int = 500,
):
    
    # Create directories for experimental logs
    sample_dir = os.path.join(workdir, "samples")
    tf.io.gfile.makedirs(sample_dir)

    tb_dir = os.path.join(workdir, "tensorboard")
    tf.io.gfile.makedirs(tb_dir)
    writer = tensorboard.SummaryWriter(tb_dir)
    
    # Create iterators for training and evaluation data loaders
    train_iter = iter(train_loader)
    eval_iter = iter(eval_loader)
    best_loss = float('inf')

    for step in range(initial_step, num_steps + 1):
        score_model.train()
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        
        x, y = x.to(device), y.to(device)
        x = scaler(x)

        optimizer.zero_grad()
        loss = diffusion_process.loss_function(score_model, x, y)
        loss.backward()
        optimizer.step()
        ema.update(score_model.parameters())

        if step % log_freq == 0:
            print(f"Step {step} - Training loss: {loss.item():.5f}")
            writer.add_scalar("loss", loss.item(), step)

        if step % eval_freq == 0:
            score_model.eval()
            with torch.no_grad():
                try:
                    eval_x, eval_y = next(eval_iter)
                except StopIteration:
                    eval_iter = iter(eval_loader)
                    eval_x, eval_y = next(eval_iter)

                eval_x, eval_y = eval_x.to(device), eval_y.to(device)
                eval_x = scaler(eval_x)
                eval_loss = diffusion_process.loss_function(score_model, eval_x, eval_y)

            print(f"Step {step} - Eval loss: {eval_loss.item():.5f}")
            writer.add_scalar("eval_loss", eval_loss.item(), step)

        if step % snapshot_freq == 0:
            save_checkpoint(
                model=score_model,
                optimizer=optimizer,
                step=step,
                loss=loss.item(),
                ema=ema,
                checkpoint_path=f"checkpoint_{step}.pth"
            )

        if step % sampling_freq == 0:
            ema.store(score_model.parameters())
            ema.copy_to(score_model.parameters())
            samples = sampling_fn(score_model)
            ema.restore(score_model.parameters())
            save_samples(samples, step)
            
    logging.info("ckpt-%d --- inception_score: %.6e, FID: %.6e, KID: %.6e" % (ckpt, inception_score, fid, kid))
