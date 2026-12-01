
# BHARATH BUILDS

## 21 DAYS TO ML ENGINEER

# DAY 19: TRANSFORMERS, LLM FUNDAMENTALS & PROMPT ENGINEERING

A beginner-friendly session covering Transformer architecture, Large Language Models (LLMs), and Prompt Engineering with practical implementation using Google Colab.

---

## Day Objectives

- Understand Transformer architecture and its importance.
- Learn tokenization and embeddings.
- Understand attention and self-attention mechanisms.
- Explore Query, Key and Value concepts.
- Understand pretraining, inference and fine-tuning.
- Learn how Large Language Models generate text.
- Understand prompt engineering techniques.
- Experiment with zero-shot, one-shot and few-shot prompting.

## Theoretical Concepts Covered

1. Why Do We Need Transformers?
2. Tokens and Tokenization
3. Word Embeddings
4. Transformer Architecture
5. Attention Mechanism
6. Self-Attention: Query, Key and Value
7. Scaled Dot-Product Attention
8. Multi-Head Attention
9. Positional Information
10. Pretraining vs Inference
11. Large Language Models (LLMs)
12. Text Generation and Hallucinations
13. Prompt Engineering
14. Zero-Shot, One-Shot and Few-Shot Prompting
15. Structure of an Effective Prompt
16. Prompt Engineering Misconceptions

## Practical Implementation

**Platform:** Google Colab

**Pre-trained Model:** `Qwen/Qwen2.5-0.5B-Instruct`

**Model Type:** Instruction-tuned Causal Language Model

**Framework:** Hugging Face Transformers

**Input Data:** Custom sample text and prompts

### Practical Steps

1. Install the required libraries.
2. Import Python libraries.
3. Load the pre-trained Qwen2.5-0.5B-Instruct model using the Hugging Face Pipeline.
4. Perform text generation.
5. Implement zero-shot prompting.
6. Implement one-shot prompting.
7. Implement few-shot prompting.
8. Compare prompting outputs using Pandas.
9. Perform text summarization.
10. Test output constraints.
11. Evaluate generated responses and model limitations.

## Working Principle

The basic workflow of a Transformer-based language model:

```text
Input Text
    |
    v
Tokenization
    |
    v
Token IDs
    |
    v
Token Embeddings + Positional Information
    |
    v
Transformer Decoder
    |
    v
Self-Attention and Feed-Forward Layers
    |
    v
Next Token Prediction
    |
    v
Generated Text
```

## Prompt Engineering Workflow

```text
Input Prompt
     |
     v
Zero-Shot Prompting
     |
     v
One-Shot Prompting
     |
     v
Few-Shot Prompting
     |
     v
Output Comparison
     |
     v
Response Evaluation
```

## Learning Outcome

By completing Day 19, we understand the fundamentals of Transformers and LLMs, explore how instruction-tuned language models generate text, and implement different prompt engineering techniques using a pre-trained Qwen model.

---

**Channel:** Bharat Builds  
**Series:** 21 Days to ML Engineer  
**Day:** 19 of 21  
**Platform:** Google Colab  
**Model:** Qwen2.5-0.5B-Instruct
