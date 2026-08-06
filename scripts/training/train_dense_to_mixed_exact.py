#!/usr/bin/env python3
from __future__ import annotations

import train


_load_checkpoint = train.load_checkpoint


def load_checkpoint_exact(
    checkpoint_path,
    model,
    optimizer,
    scheduler,
    device,
    rank,
    config=None,
):
    step, epoch, _, rng_state = _load_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler,
        device,
        rank,
        config=None,
    )
    resume_micro_step = step * config.gradient_accumulation_steps
    if train.is_main_process(rank):
        print(
            "Preserving checkpoint optimizer/scheduler state; "
            f"adjusting resume micro-step to {resume_micro_step}."
        )
    return step, epoch, resume_micro_step, rng_state


train.load_checkpoint = load_checkpoint_exact


if __name__ == "__main__":
    train.main()
