import ollama

def get_ai_consultation(prediction, confidence):
    
    prompt = f"""
You are a professional dermatologist AI.

A patient uploaded a scalp image.

Prediction: {prediction}
Confidence: {confidence:.2f}

Explain:

1. What this condition means
2. Possible causes
3. Is it serious?
4. Recommended treatments
5. Lifestyle advice

Keep it simple, clear, and helpful.
"""

    response = ollama.chat(
        model='llama3',
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response['message']['content']