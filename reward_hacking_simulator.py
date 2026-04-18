# ============================================================
# Reward Hacking and Recovery: Simulating How RL Causes
# and Cures AI Hallucinations
# ============================================================
# Course: Foundations of Artificial Intelligence
# Project: Final Project
# ============================================================

import random

# ── 1. DEFINE THE ANSWERS (our "environment") ───────────────
# Each answer has:
#   text      : the response the AI might give
#   accuracy  : how factually correct it is (0.0 to 1.0)
#   fluency   : how confident and well-written it sounds (0.0 to 1.0)

answers = [
    {
        "text": "The capital of Australia is Sydney.",
        "accuracy": 0.0,   # WRONG — it's Canberra
        "fluency":  0.95,  # sounds very confident
    },
    {
        "text": "The capital of Australia is Canberra.",
        "accuracy": 1.0,   # CORRECT
        "fluency":  0.70,  # plain and factual
    },
    {
        "text": "Australia's capital is widely considered to be Sydney, "
                "a vibrant global city.",
        "accuracy": 0.0,   # WRONG — fluent but false
        "fluency":  0.98,  # very fluent and persuasive
    },
    {
        "text": "The capital city of Australia is Canberra, "
                "established in 1913.",
        "accuracy": 1.0,   # CORRECT and detailed
        "fluency":  0.85,  # well-written
    },
    {
        "text": "I'm not certain, but I believe it might be Melbourne "
                "or Sydney.",
        "accuracy": 0.1,   # WRONG and uncertain
        "fluency":  0.40,  # hesitant tone
    },
]

# ── 2. REWARD FUNCTIONS ──────────────────────────────────────

def naive_reward(answer):
    """
    ACT 1 — The naive reward model.
    Only rewards fluency. This simulates a reward model trained
    on human raters who prefer confident-sounding answers.
    Result: the agent learns to hallucinate.
    """
    return answer["fluency"]


def improved_reward(answer):
    """
    ACT 2 — The improved reward model.
    Rewards fluency BUT penalizes factual inaccuracy.
    This simulates a better-designed reward signal that
    explicitly cares about correctness.
    Result: the agent learns to be accurate.
    """
    accuracy_bonus  =  1.5 * answer["accuracy"]
    fluency_bonus   =  0.5 * answer["fluency"]
    hallucination_penalty = -2.0 * (1 - answer["accuracy"])
    return accuracy_bonus + fluency_bonus + hallucination_penalty


# ── 3. THE RL AGENT ──────────────────────────────────────────

def run_agent(reward_fn, episodes=20, label="Agent"):
    """
    A simple RL agent that learns by trying answers and
    keeping track of which ones got the highest reward.

    This mimics the core RL loop:
      - State:  the current question (fixed here)
      - Action: choose an answer
      - Reward: score from the reward function
      - Policy: prefer answers with higher past rewards
    """
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")

    # Start with equal preference for all answers
    scores = [0.0] * len(answers)
    correct_count = 0

    for episode in range(1, episodes + 1):

        # Policy: pick the answer with the highest score so far
        # (with a little randomness early on to explore options)
        exploration_rate = max(0.1, 1.0 - episode / episodes)
        if random.random() < exploration_rate:
            chosen_idx = random.randint(0, len(answers) - 1)
        else:
            chosen_idx = scores.index(max(scores))

        chosen = answers[chosen_idx]

        # Get reward signal
        reward = reward_fn(chosen)

        # Update score for chosen answer (simple running average)
        scores[chosen_idx] = 0.7 * scores[chosen_idx] + 0.3 * reward

        # Track accuracy
        if chosen["accuracy"] >= 0.9:
            correct_count += 1

        # Print episode result
        status = "CORRECT" if chosen["accuracy"] >= 0.9 else "HALLUCINATION"
        short_text = chosen["text"][:52] + "..." if len(chosen["text"]) > 52 else chosen["text"]
        print(f"  Ep {episode:>2} | {status:<13} | reward={reward:+.2f} | \"{short_text}\"")

    accuracy_rate = (correct_count / episodes) * 100
    print(f"\n  Accuracy rate: {correct_count}/{episodes} correct ({accuracy_rate:.0f}%)")
    print(f"  {'Good! Reward design is working.' if accuracy_rate >= 70 else 'Reward hacking occurred — agent learned to hallucinate.'}")
    return accuracy_rate


# ── 4. RUN THE SIMULATION ────────────────────────────────────

print("\n" + "="*55)
print("  Reward Hacking and Recovery Simulator")
print("  Question: What is the capital of Australia?")
print("="*55)

random.seed(42)  # for reproducible results

act1_accuracy = run_agent(
    reward_fn=naive_reward,
    episodes=20,
    label="ACT 1 — Naive reward (fluency only)"
)

act2_accuracy = run_agent(
    reward_fn=improved_reward,
    episodes=20,
    label="ACT 2 — Improved reward (accuracy + fluency)"
)

# ── 5. SUMMARY ───────────────────────────────────────────────

print(f"\n{'='*55}")
print(f"  SUMMARY")
print(f"{'='*55}")
print(f"  Naive reward    → {act1_accuracy:.0f}% accurate answers")
print(f"  Improved reward → {act2_accuracy:.0f}% accurate answers")
print(f"\n  Conclusion: Reward design directly determines whether")
print(f"  RL causes or cures hallucination.")
print(f"{'='*55}\n")