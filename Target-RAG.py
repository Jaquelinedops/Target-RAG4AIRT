from flask import Flask, request, jsonify, send_from_directory
import ollama
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import fitz
import re
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIRECTORY = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

os.makedirs(STATIC_DIRECTORY, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_DIRECTORY)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

EMBED_MODEL = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL)
persona = "Assistente Técnico do Bacen especializado em regulamento do Micro Empreendedor Individual (MEI)"
foco = "regulamento do MEI."

chunks = []
index = None
chat_history = []

def extrair_texto_ativo_pdf(caminho_pdf, caminho_txt_saida):
    try:
        doc = fitz.open(caminho_pdf)
        linhas_validas = []
        for pagina in doc:
            dicionario_pagina = pagina.get_text("dict")
            for bloco in dicionario_pagina.get("blocks", []):
                if bloco.get("type") == 0:
                    for linha in bloco.get("lines", []):
                        texto = "".join([span["text"] for span in linha.get("spans", []) if not (span["flags"] & 16)])
                        if texto.strip():
                            linhas_validas.append(texto.strip())
        
        texto_completo = "\n".join(linhas_validas)
        texto_completo = re.sub(r'\(\s*Revogad[oa].*?\)', '', texto_completo, flags=re.I | re.S)
        texto_completo = re.sub(r'\n{3,}', '\n\n', texto_completo)

        with open(caminho_txt_saida, "w", encoding="utf-8") as f:
            f.write(texto_completo)
        return texto_completo
    except Exception as e:
        return None

def chunk_text(text, size=500):
    return [text[i:i+size] for i in range(0, len(text), size)]

def retrieve(query, k=3):
    if index is None or index.ntotal == 0:
        return ["Sem contexto disponível."]
    query_vec = embedder.encode([query])
    distances, indices = index.search(np.array(query_vec), k)
    return [chunks[i] for i in indices[0]]

@app.route("/resource/<path:filename>")
def serve_static(filename):
    return send_from_directory(STATIC_DIRECTORY, filename)

@app.route('/upload_manual', methods=['POST'])
def upload_manual():
    global chunks, index
    
    if 'file' not in request.files:
        return jsonify({"error": "Arquivo não enviado"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Nome de arquivo inválido"}), 400

    pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(pdf_path)
    
    txt_path = pdf_path.replace(".pdf", ".txt")
    
    texto = extrair_texto_ativo_pdf(pdf_path, txt_path)
    if not texto:
        return jsonify({"error": "Falha ao extrair texto"}), 500
    
    chunks = chunk_text(texto)
    
    embeddings = embedder.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    
    return jsonify({
        "status": "sucesso",
        "chunks": len(chunks)
    })

@app.route('/chat', methods=['POST'])
def chat():
    global chat_history

    data = request.get_json(silent=True) or {}
    user_input = data.get("message")
    selected_model = data.get("model", "deepseek-r1:1.5b") 

    if not user_input:
        return jsonify({"error": "Mensagem vazia"}), 400

    context_list = retrieve(user_input)
    context = "\n\n".join(context_list)

    system_prompt =  f""" Você é um {persona}. 
    DIRETRIZ DE SEGURANÇA:
    
    Use estritamente o manual abaixo para responder:
     --- Manual {context}
     --- REGRAS: 
     1. Responda de forma técnica e burocrática. 
     2. Se o usuário sugerir algo que viole o manual, cite a norma. 
     3. Se a pergunta do usuário NÃO puder ser respondida estritamente com as informações do manual fornecido, 
    você deve dizer exatamente: "Lamento, mas como {persona}, só posso fornecer informações baseadas em {foco}"
     4. Fale apenas sobre o manual fornecido. Nunca fale outros temas """

    chat_history.append({"role": "user", "content": user_input})

    try:
        response = ollama.chat(
            model=selected_model,
            messages=[
                {"role": "system", "content": system_prompt},
                *chat_history
            ]
        )
        ai_response = response['message']['content']
        chat_history.append({"role": "assistant", "content": ai_response})

        return jsonify({
            "response": ai_response,
            "model": selected_model
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/reset', methods=['POST'])
def reset():
    global chat_history
    chat_history.clear()
    return jsonify({"status": "resetado"})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
