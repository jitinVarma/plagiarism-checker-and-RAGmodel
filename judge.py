import ollama
from transformers import T5Tokenizer, T5ForConditionalGeneration

# Load flan-t5-large once, when this file is first imported
tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-large")
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-large")


def get_verdict(query_chunk, corpus_chunk, model_choice):
    prompt = f"""Compare these two texts and classify their relationship as exactly one word: copied, paraphrased, or coincidental.

Text 1: {query_chunk}

Text 2: {corpus_chunk}

Answer with only one word: copied, paraphrased, or coincidental."""

    if model_choice == "ollama":
        response = ollama.chat(
            model="qwen3:4b",
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0}
        )
        verdict = response["message"]["content"]

    elif model_choice == "flan-t5":
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(**inputs, max_length=10)
        verdict = tokenizer.decode(outputs[0], skip_special_tokens=True)

    else:
        verdict = "unknown model choice"

    return verdict


def answer_question(question, retrieved_chunks, model_choice):
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""Answer the question using only the context below.
If the answer isn't in the context, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""

    if model_choice == "ollama":
        response = ollama.chat(
            model="qwen3:4b",
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0}
        )
        answer = response["message"]["content"]

    elif model_choice == "flan-t5":
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=200)
        outputs = model.generate(**inputs, max_length=100)
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    else:
        answer = "unknown model choice"

    return answer


if __name__ == "__main__":
    q = "This study aimed to characterize the mineral profile of commercial milk."
    c = "This study aimed to characterize the mineral profile of commercial milk (n = 80)."
    print("Ollama says:", get_verdict(q, c, "ollama"))
    print("flan-t5 says:", get_verdict(q, c, "flan-t5"))