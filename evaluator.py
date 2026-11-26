import json
import re
from PIL import Image
from pipeline import _run_qwen_chat


def score_plating_image(available_ingredients: str, generated_image: Image.Image) -> dict:
    """Local VLM-as-a-Judge returning structured 1-5 scores for Condition C ranking and human correlation."""
    prompt_text = (
        f"Evaluate this food plating image against the user's actual available ingredients: [{available_ingredients}].\n"
        "Score each criterion from 1 (poor) to 5 (excellent):\n"
        "- ingredient_fidelity: 5 if it uses ONLY the listed ingredients; 1 if it adds unmentioned garnishes, sauces, or sides.\n"
        "- compositional_balance: 5 if 30-40% of the plate is clean negative space with a clear focal point; 1 if messy/overcrowded.\n"
        "- reproducibility: 5 if a home cook could realistically plate this; 1 if physically impossible.\n"
        "Return ONLY valid JSON with keys: "
        '{"ingredient_fidelity": <int 1-5>, "compositional_balance": <int 1-5>, "reproducibility": <int 1-5>, "critique": "<1 sentence>"}'
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": generated_image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    raw = _run_qwen_chat(messages, max_new_tokens=160, temperature=0.0)
    try:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
        fid = int(data.get("ingredient_fidelity", 3))
        bal = int(data.get("compositional_balance", 3))
        rep = int(data.get("reproducibility", 3))
        data["total_score"] = fid + bal + rep
        return data
    except Exception:
        return {
            "ingredient_fidelity": 0,
            "compositional_balance": 0,
            "reproducibility": 0,
            "total_score": 0,
            "critique": f"Parse fallback: {raw[:120]}",
        }