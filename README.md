# Reward Hacking Simulator

A simple Python simulation demonstrating how reward design in Reinforcement Learning from Human Feedback (RLHF) can both cause and cure AI hallucination.

Built as part of a final project for a Foundations of Artificial Intelligence course.

---

## What it does

The simulator models a simplified RLHF training loop — without a real language model or any ML libraries. An agent chooses between 5 pre-written answers to the question *"What is the capital of Australia?"* across 20 training episodes, learning which answer to prefer based on a reward signal.

It runs twice:

- **Act 1 — Naive reward:** reward = fluency score only. The agent learns to prefer confident-sounding answers, even wrong ones. This demonstrates reward hacking and hallucination.
- **Act 2 — Improved reward:** reward = accuracy bonus + fluency bonus − hallucination penalty. The agent learns to prefer correct answers. This demonstrates how better reward design fixes the problem.

---

## How to run

No external libraries required — only Python's built-in `random` module.

```bash
python reward_hacking_simulator.py
```

---

## Key concepts illustrated

- Reinforcement learning: agent, action, reward, policy
- RLHF (Reinforcement Learning from Human Feedback)
- Reward hacking and Goodhart's Law
- Epsilon-greedy exploration vs. exploitation

---

## AI disclosure

This code was generated with the assistance of Claude (Anthropic), an AI assistant. It was not written by the author from scratch. The author reviewed the code, verified that it correctly reflects the concepts described in the accompanying report, and made decisions about its design and scope.

---

## Project context

This simulator is the practical component of the report:
*"Reward Hacking and Recovery: Simulating How RL Causes and Cures AI Hallucinations"*
Foundations of Artificial Intelligence — Final Project
