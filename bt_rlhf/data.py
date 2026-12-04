"""Load and preprocess the OpenAI/WebGPT comparisons dataset."""

import pandas as pd
from datasets import load_dataset


def _normalize(example: dict) -> dict | None:
    q = example.get("question", {})
    question = q.get("full_text")
    if question is None:
        return None

    if "answer_0" in example and "answer_1" in example:
        a0, a1 = example["answer_0"], example["answer_1"]
    elif (
        "answers" in example
        and isinstance(example["answers"], list)
        and len(example["answers"]) == 2
    ):
        a0 = example["answers"][0].get("text", example["answers"][0])
        a1 = example["answers"][1].get("text", example["answers"][1])
    else:
        return None

    winner = int(example.get("winner", 0))
    preferred = a0 if winner == 0 else a1
    dispreferred = a1 if winner == 0 else a0

    return {
        "question": question,
        "preferred": str(preferred),
        "dispreferred": str(dispreferred),
        "winner": winner,
        "judge": example.get("judge", "human"),
        "question_id": example.get("question_id"),
    }


def load_webgpt_comparisons(human_only: bool = True) -> pd.DataFrame:
    """
    Download and return the OpenAI/WebGPT comparisons dataset as a DataFrame.

    Parameters
    ----------
    human_only : keep only rows annotated by human judges (default True,
                 matching the paper's setup)

    Returns
    -------
    DataFrame with columns: question, preferred, dispreferred, winner, judge,
    question_id
    """
    ds = load_dataset("openai/webgpt_comparisons", split="train")
    rows = [_normalize(x) for x in ds]
    rows = [r for r in rows if r is not None]
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["question", "preferred", "dispreferred"])
    if human_only:
        df = df[df["judge"] == "human"].reset_index(drop=True)
    return df
