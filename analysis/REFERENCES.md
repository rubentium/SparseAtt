# References

Every entry below was verified by fetching the arXiv abstract page and confirming the
title matches the identifier. No entry is reconstructed from memory. Author lists are
given in the standard short form; the full author lists are on the linked pages.

## Sparse and long-context attention

- **Longformer: The Long-Document Transformer.** Beltagy, Peters, Cohan. arXiv:2004.05150, 2020.
  <https://arxiv.org/abs/2004.05150>
- **Big Bird: Transformers for Longer Sequences.** Zaheer et al. NeurIPS 2020. arXiv:2007.14062.
  <https://arxiv.org/abs/2007.14062>
- **Efficient Streaming Language Models with Attention Sinks.** Xiao, Tian, Chen, Han, Lewis.
  ICLR 2024. arXiv:2309.17453. <https://arxiv.org/abs/2309.17453>
- **H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.**
  Zhang et al. NeurIPS 2023. arXiv:2306.14048. <https://arxiv.org/abs/2306.14048>
- **Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference.** Tang et al.
  ICML 2024. arXiv:2406.10774. <https://arxiv.org/abs/2406.10774>
- **MoBA: Mixture of Block Attention for Long-Context LLMs.** Lu et al. arXiv:2502.13189, 2025.
  <https://arxiv.org/abs/2502.13189>
- **Landmark Attention: Random-Access Infinite Context Length for Transformers.**
  Mohtashami, Jaggi. NeurIPS 2023. arXiv:2305.16300. <https://arxiv.org/abs/2305.16300>
  (Source of the passkey-retrieval probe used in this paper.)

## Long-context benchmarks

- **RULER: What's the Real Context Size of Your Long-Context Language Models?** Hsieh et al.
  COLM 2024. arXiv:2404.06654. <https://arxiv.org/abs/2404.06654>
- **LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.** Bai et al.
  ACL 2024. arXiv:2308.14508. <https://arxiv.org/abs/2308.14508>

## Corpora

- **Compressive Transformers for Long-Range Sequence Modelling.** Rae et al. ICLR 2020.
  arXiv:1911.05507. <https://arxiv.org/abs/1911.05507> (Introduces the PG19 corpus.)
- **The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.** Penedo et al.
  NeurIPS 2024 Datasets & Benchmarks. arXiv:2406.17557. <https://arxiv.org/abs/2406.17557>

## Downstream evaluation suites

- **Measuring Massive Multitask Language Understanding (MMLU).** Hendrycks et al. ICLR 2021.
  arXiv:2009.03300. <https://arxiv.org/abs/2009.03300>
- **Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge.**
  Clark et al. arXiv:1803.05457, 2018. <https://arxiv.org/abs/1803.05457>
- **Training Verifiers to Solve Math Word Problems (GSM8K).** Cobbe et al. arXiv:2110.14168, 2021.
  <https://arxiv.org/abs/2110.14168>

## Model family

- **Qwen3 Technical Report.** Yang et al. arXiv:2505.09388, 2025. <https://arxiv.org/abs/2505.09388>
  (Our 3B tier follows the Qwen3 3B architecture configuration.)

## Still to be supplied by the authors

These are not literature citations and cannot be resolved by a bibliography pass. They are
numbers and settings that must be copied from our own released configuration files before
the archival version:

- Exact optimizer, LR schedule, warmup, batch size, tokenizer and data-mixture settings per tier.
- Training-time cost per arm (see the compute-matching item in `BLIND_REVIEW_ERRATA.md`, O2).
- The `lm-eval` harness version and commit used for the downstream suites.
- Environment lockfile and the exact analysis-script commit for the archival artifact.
