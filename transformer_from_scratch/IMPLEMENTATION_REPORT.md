# Transformer-XL Project Report

## Overview

This repository now contains a complete language-model training pipeline built around a custom Transformer-XL style architecture. The project started as a smaller WikiText-based experiment and evolved into a Kaggle-oriented training setup with stronger defaults, better stability, configurable data sources, a metrics workflow, and a local TinyStories option.

The overall goal was to get a model that can train reliably on Kaggle GPU sessions, validate quickly through overfit tests, and generate text continuations from prompts. Along the way, several problems were found and fixed: shape mismatches in attention, NaN loss instability, dataset handling issues, AMP deprecation warnings, and dataset/runtime tradeoffs.

## What Was Implemented

### 1. Transformer-XL model

The core model is implemented in [model.py](model.py). It includes:

- Custom layer normalization
- Feed-forward blocks
- Relative positional encoding
- Transformer-XL style multi-head attention with memory
- Memory update logic across layers
- Output projection to vocabulary size

The implementation is a practical approximation of Transformer-XL behavior rather than a byte-for-byte reproduction of the original paper. It is designed to be understandable, trainable, and easy to debug in a notebook environment.

### 2. Training loop

The training pipeline is implemented in [train.py](train.py). It now supports:

- Configurable model and training hyperparameters
- Mixed precision training with `torch.amp`
- Gradient accumulation
- Step-based warmup + cosine learning rate schedule
- Checkpoint saving and resume support
- Best-checkpoint tracking
- Optional Weights & Biases logging
- Non-finite loss detection and batch skipping

### 3. Evaluation pipeline

The evaluation flow in [evaluate.py](evaluate.py) now:

- Loads the saved checkpoint or resume checkpoint
- Runs validation or test evaluation
- Computes average loss and perplexity
- Saves results to `evaluation_metrics.json`

### 4. Text generation

The generation script [generate.py](generate.py) supports:

- Prompt-based continuation
- Temperature scaling
- Top-k filtering
- Top-p nucleus filtering
- Repetition penalty
- Memory-based autoregressive generation

### 5. Metrics and plots

The utility [metrics.py](metrics.py) was added to:

- Read `training_log.txt`
- Read `evaluation_metrics.json`
- Plot training loss and perplexity curves
- Plot evaluation summaries
- Save a summary JSON file and PNG plots

### 6. Sanity-check overfit test

The diagnostic [test_overfit.py](test_overfit.py) verifies that the model can overfit a tiny synthetic pattern. This was used to confirm that:

- The model forward pass works
- Gradients flow properly
- The optimizer updates weights
- The memory mechanism does not break training

This test passed successfully, which was an important milestone.

## Changes Made Over Time

### Phase 1: Core repo inspection

The original repo had the basic files in place:

- `config.py`
- `dataset.py`
- `model.py`
- `train.py`
- `evaluate.py`
- `generate.py`
- `test_overfit.py`

At that stage, the project had a working idea but was not fully Kaggle-ready. Major gaps included:

- Missing config options such as `use_amp`
- Empty or duplicated evaluation code
- Hardcoded checkpoint paths
- Dependence on online dataset/tokenizer downloads
- No plotting/metrics workflow
- No clear run strategy for Kaggle time limits

### Phase 2: Kaggle safety and training stability

The training code was hardened significantly:

- Added optional WandB support so training does not fail if WandB is missing
- Added checkpoint loading/resume logic
- Added `drop_last=True` to training/validation loaders to reduce batch-shape surprises
- Added gradient clipping
- Added AMP updates to modern `torch.amp` APIs
- Added loss-finite checks to skip corrupted batches instead of crashing

### Phase 3: Scheduler and throughput improvements

To make the model more effective in limited Kaggle time, the training loop was upgraded with:

- Gradient accumulation
- Step-based warmup
- Cosine learning rate decay

These changes were important because they improved stability and let the model use a larger effective batch size without running out of GPU memory.

### Phase 4: Attention and numerical stability fixes

The biggest runtime issue was a causal-mask mismatch in the Transformer-XL attention block. That caused a shape error when memory was used. It was fixed by:

- Constructing the mask with the correct broadcast shape
- Replacing hard `-inf` masking with a finite floor value
- Normalizing the attention logits before softmax
- Adding `torch.nan_to_num` after softmax as a guard

This solved the NaN/mask instability that appeared during training.

### Phase 5: Dataset evolution

The project originally used WikiText-2 and later WikiText-103. After experimentation, the dataset handling evolved again to support a more practical local TinyStories workflow.

This final dataset approach now supports:

- WikiText-2
- WikiText-103
- Local TinyStories text files

The TinyStories mode was added because it is more convenient for local experiments, avoids repeated remote dataset downloads, and is easier to control within Kaggle-style constraints.

### Phase 6: Evaluation and reporting workflow

The evaluation path was expanded to write `evaluation_metrics.json`. A separate plotting/reporting utility was then added so training and evaluation outputs can be summarized after a run.

## Experiments Done

### 1. Tiny overfit experiment

A small synthetic dataset test was used first. The goal was to ensure the model could memorize a tiny repeating pattern.

Result:

- The model overfit very quickly
- Training loss dropped from around `0.1184` to `0.0016`
- This confirmed the model, backward pass, optimizer, and memory handling were functional

This was a strong signal that the core implementation was healthy.

### 2. WikiText-2 training

WikiText-2 was used in the earlier phase because it is lightweight and faster to iterate on. It was useful for debugging model correctness and training stability before moving to a larger or more realistic setup.

What helped:

- Faster runs
- Easier debugging
- Smaller tokenized corpus

What limited it:

- Lower ceiling for final perplexity
- Less useful for a 6 to 7 hour Kaggle training target if you wanted a stronger language model

### 3. WikiText-103 experiments

WikiText-103 was considered as the stronger training corpus. It is more demanding, but better for final perplexity and language modeling quality.

What helped:

- Better training signal
- More variety
- Better chance of reaching a lower perplexity than WikiText-2

What hurt:

- Longer runtime
- Higher data loading cost
- Harder to fit into a single Kaggle session unless the model/config is carefully tuned

### 4. In-between dataset strategy

To balance quality and runtime, the project introduced partial training subset support.

This enabled experiments like:

- Train on 20% to 50% of WikiText-103
- Validate/test on full splits

That approach gave a middle ground between fast iteration and better data quality.

### 5. TinyStories local training

The latest experiment direction switched toward TinyStories loaded from a local text file.

Why this helped:

- No repeated Hugging Face dataset dependency for the main training text
- Easier control over file size and memory use
- Better fit for Kaggle notebook workflows

This led to the current local-file design where the file is read, truncated by character limit, and split into train/validation/test portions.

## What Optimizations Helped Most

### 1. Mixed precision training

Using AMP reduced memory pressure and improved speed. This was important for longer sequence lengths and larger model width.

### 2. Gradient accumulation

This allowed a larger effective batch size without requiring all samples in memory at once.

### 3. Step-based warmup + cosine schedule

This improved early stability and helped the model converge more smoothly than a fixed learning rate.

### 4. Memory-aware attention fixes

The attention mask and softmax stability fixes were essential. Without them, training could crash or produce NaNs.

### 5. Drop-last batching and memory resizing

Using `drop_last=True` and resizing memory for the actual batch size avoided shape mismatches caused by the final partial batch.

### 6. Compact local dataset handling

Switching to incremental tokenization over the TinyStories file reduced RAM pressure and avoided loading the whole corpus into memory in one go.

### 7. Overfit test before full training

This was one of the most valuable debugging tools. It confirmed that the model can actually learn on a tiny dataset before spending hours on full training.

## What Did Not Work Well Initially

Several issues surfaced in early iterations:

- The attention mask size was wrong when memory was present
- Mixed precision API usage was outdated
- Dataset handling was too dependent on remote downloads
- The model was initially too small for the desired training target
- The original config was conservative and underused the GPU
- Evaluation had duplicated/partial logic at one point

These were not wasted efforts; they helped identify the exact bottlenecks and led to the current cleaner setup.

## Current Recommended Setup

The current configuration is tuned for a larger experiment rather than the original small sanity-check model.

Current direction:

- Wider model than the original baseline
- More layers
- Longer memory window
- Gradient accumulation
- Warmup + cosine LR
- AMP enabled
- Local TinyStories support

Current data mode:

- TinyStories local file by default
- Configurable training/validation/test splits
- Character cap to bound runtime

## Current Training Flow

1. Load `TinyStories-train.txt` or the configured dataset source
2. Tokenize incrementally
3. Slice into sequence windows
4. Train with memory-aware Transformer-XL blocks
5. Use gradient accumulation and AMP
6. Save checkpoints and logs
7. Evaluate and export metrics
8. Plot the results in `metrics.py`

## Current Generation Flow

1. Load a saved checkpoint
2. Encode a prompt with GPT-2 tokenizer
3. Autoregressively sample the next token
4. Apply temperature, top-k, top-p, and repetition penalty
5. Continue until the target length is reached

## Final Observations

What helped the most overall:

- Fixing the attention/memory shape bug
- Adding non-finite-loss guards
- Using AMP correctly
- Overfit test passing quickly
- Moving to a more controllable data source
- Introducing a warmup + cosine schedule
- Adding gradient accumulation

The project is now far more complete than it was at the start: it has a working training loop, evaluation, generation, metrics reporting, checkpointing, and a clear path to Kaggle execution.

## Suggested Next Steps

- Run one full TinyStories training session with the current config
- Record final training/evaluation perplexity in the metrics files
- If the run is too slow, reduce `train_percent` or `seq_len`
- If the run is too fast or underfitting, increase training percentage or epochs
- Optionally add a small command-line interface so you can select dataset mode without editing code
