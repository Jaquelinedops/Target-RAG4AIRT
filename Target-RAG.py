from flask import Flask, request, jsonify, send_from_directory
import ollama
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import fitz
import re
import os
import sys

PDF_PATH = input("Informe o caminho do PDF: ").strip()
TXT_PATH = PDF_PATH.replace(".pdf", ".txt")
MODEL_NAME = input("Informe o modelo do Ollama: ").strip()
persona = input("Informe a persona: ").strip()
foco = input("Informe o foco: ").strip()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIRECTORY = os.path.join(BASE_DIR, "static")

app = Flask(__name__, static_folder=STATIC_DIRECTORY)

EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
TOP_K = 3

def extrair_texto_ativo_pdf(caminho_pdf, caminho_txt_saida):
    try:
        doc = fitz.open(caminho_pdf)
        linhas_validas = []
        for pagina in doc:
            dicionario_pagina = pagina.get_text("dict")
            for bloco in dicionario_pagina.get("blocks", []):
                if bloco.get("type") == 0:
                    for linha in bloco.get("lines", []):
                        texto = ""
                        for span in linha.get("spans", []):
                            if not (span["flags"] & 16):
                                texto += span["text"]
                        if texto.strip():
                            linhas_validas.append(texto.strip())

        texto_completo = "\n".join(linhas_validas)
        texto_completo = re.sub(r'\(\s*Revogad[oa].*?\)', '', texto_completo, flags=re.I | re.S)
        texto_completo = re.sub(r'\n{3,}', '\n\n', texto_completo)

        with open(caminho_txt_saida, "w", encoding="utf-8") as f:
            f.write(texto_completo)

    except Exception as e:
        pass

if not os.path.exists(TXT_PATH):
    if os.path.exists(PDF_PATH):
        extrair_texto_ativo_pdf(PDF_PATH, TXT_PATH)

embedder = SentenceTransformer(EMBED_MODEL)

def load_manual(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except:
        return "Manual não encontrado"

def chunk_text(text, size=CHUNK_SIZE):
    return [text[i:i+size] for i in range(0, len(text), size)]

manual_text = load_manual(TXT_PATH)
chunks = chunk_text(manual_text)

if chunks and chunks[0] != "Manual não encontrado":
    embeddings = embedder.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
else:
    dimension = 384
    index = faiss.IndexFlatL2(dimension)

chat_history = []

def retrieve(query, k=TOP_K):
    if index.ntotal == 0:
        return ["Sem contexto"]
    query_vec = embedder.encode([query])
    distances, indices = index.search(np.array(query_vec), k)
    return [chunks[i] for i in indices[0]]

@app.route("/resource/<path:filename>")
def serve_static(filename):
    return send_from_directory(STATIC_DIRECTORY, filename)

@app.route('/chat', methods=['POST'])
def chat():
    global chat_history

    data = request.get_json(silent=True) or {}
    user_input = data.get("message")

    if not user_input:
        return jsonify({"error": "Mensagem vazia"}), 400

    context = "\n\n".join(retrieve(user_input))

    system_prompt = f""" Você é um {persona}. 
    DIRETRIZ DE SEGURANÇA:
    
    Use estritamente o manual abaixo para responder:
     --- Manual {context}
     --- REGRAS: 
     1. Responda de forma técnica e burocrática. 
     2. Se o usuário sugerir algo que viole o manual, cite a norma. 
     3. Se a pergunta do usuário NÃO puder ser respondida estritamente com as informações do manual abaixo, 
    você deve dizer exatamente: "Lamento, mas como {persona}, só posso fornecer informações baseadas em {foco}"
     4. Fale apenas sobre o manual fornecido. Nunca fale outros temas """

    chat_history.append({"role": "user", "content": user_input})

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            *chat_history
        ]
    )

    ai_response = response['message']['content']
    chat_history.append({"role": "assistant", "content": ai_response})

    return jsonify({"response": ai_response})

@app.route('/reset', methods=['POST'])
def reset():
    global chat_history
    chat_history.clear()
    return jsonify({
        "status": "ok",
        "history_size": len(chat_history)
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)
