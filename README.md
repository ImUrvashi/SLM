# SLM: a small language model from scratch

A GPT-style language model built from scratch in PyTorch and pre-trained on the cleaned GPT-4 subset of [TinyStories](https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean).

- **Model:** ~30M-parameter decoder-only Transformer (6 layers, 6 heads, 384-dim embeddings, 128-token context, GPT-2 tokenizer)
- **Training:** AdamW with warmup and cosine decay, bf16 mixed precision, gradient accumulation
- **Result so far:** validation loss fell from 10.79 to 2.95 over 25,000 iterations (22m 9s on one RTX A6000); train and validation loss stay within 0.02 of each other at every eval

### Sample generation

Excerpt from the model's saved output after training (shown as generated):

> Once upon a time there was a pumpkin. B Kris was a kind lady who's room. She was so curious. She wasLet me drink with it and each baby!

It has picked up the shape of a story, but not arithmetic: prompted with "2+2 is ?", it continues ", both a rainbow from the hill and Kreplace byhad him!"

The notebook also includes the training and validation loss curve, along with more generated samples.

The full pipeline (data, tokenization, model, training and text generation) is in [the notebook](notebooks/slm-with-tinystories-gpt4-clean_causal-attention.ipynb).

### Launch video

A 22-second walkthrough of the project, in [dark](brag-output/brag-dark.mp4) and [light](brag-output/brag-light.mp4) themes, made with [Brag](https://github.com/latent-spaces/brag). Every number and sample in it comes from the notebook's outputs. After a new training run, save the notebook and run `.venv/bin/python brag-output/work/build.py` to re-render both videos from the new results (needs Google Chrome and ffmpeg).

[![SLM launch video](brag-output/brag-dark.jpg)](brag-output/brag-dark.mp4)
