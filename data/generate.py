"""
Make a tiny demo CSV of sentences.

This is only so the API has something to search if the big corpus index has not
been built yet. The real evaluation runs on a proper benchmark (see
eval_relevance.py) and the large index is built by build_corpus.py.
"""

import os
import random

import pandas as pd


def generate_demo_data(num_samples=1000):
    topics = [
        "Machine Learning", "Quantum Computing", "Sustainable Energy",
        "Blockchain Technology", "Genomics", "Space Exploration",
        "Artificial Intelligence", "Robotics", "Nanotechnology", "Climate Change",
    ]
    templates = [
        "A study on {} and its impact on modern society.",
        "Recent advances in {} have led to new discoveries.",
        "Adding {} to existing infrastructure is still a challenge.",
        "How {} is shaping the future of global industries.",
        "Looking at the link between {} and ethics.",
        "A review of {} research and case studies.",
        "New uses of {} in emerging markets.",
        "The role of {} in solving environmental problems.",
        "Future trends in {} and what they mean for the economy.",
        "Checking how well {} systems work in the real world.",
    ]

    rows = []
    for i in range(num_samples):
        topic = random.choice(topics)
        rows.append({
            "id": i,
            "topic": topic,
            "text": random.choice(templates).format(topic),
        })

    df = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(__file__), "semantic_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {num_samples} demo rows at {out_path}")


if __name__ == "__main__":
    generate_demo_data()
