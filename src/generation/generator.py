from dotenv import load_dotenv
from groq import Groq

load_dotenv()      # reads your key
client = Groq()


def generate_answer(question, results):
    context = "\n\n".join(
        f"[Page {chunk['metadata']['page']}]\n{chunk['text']}"
        for chunk, score in results
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": "Answer only from the context. "
             "Cite page numbers. If it's not there, say you don't know."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )

    return response.choices[0].message.content