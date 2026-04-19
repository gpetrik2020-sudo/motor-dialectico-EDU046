import os
import json
import re
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Cargar RAG ────────────────────────────────────────────────────────────────
RAG_PATH = os.path.join(os.path.dirname(__file__), "resultado_semantico_7f9a28c3.json")
with open(RAG_PATH, "r", encoding="utf-8") as f:
    _rag_data = json.load(f)

NODOS = [
    {
        "id":         lote["nodo_semantico"]["chunk_id"],
        "fuente":     lote["fuente"].replace(".docx", ""),
        "proposicion": lote["nodo_semantico"].get("proposicion_nuclear", ""),
        "texto":      lote["texto_crudo"][:600],
    }
    for lote in _rag_data["lotes"]
    if lote["nodo_semantico"].get("proposicion_nuclear")
]

# ── Búsqueda de nodos relevantes (keyword simple) ─────────────────────────────
def buscar_nodos(pregunta: str, top_n: int = 5) -> list:
    palabras = set(re.sub(r'[^\w\s]', '', pregunta.lower()).split())
    stopwords = {"el","la","los","las","un","una","de","del","que","es","en",
                 "y","a","se","no","con","por","su","para","como","qué","cómo"}
    palabras -= stopwords

    scored = []
    for n in NODOS:
        texto = (n["proposicion"] + " " + n["fuente"]).lower()
        score = sum(1 for p in palabras if p in texto)
        if score > 0:
            scored.append((score, n))

    scored.sort(key=lambda x: -x[0])
    return [n for _, n in scored[:top_n]]

# ── Modelos ───────────────────────────────────────────────────────────────────
class Pregunta(BaseModel):
    mensaje: str
    historial: list = []   # [{role, content}, ...]

# ── Rutas ─────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def home():
    return """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tutor EDU046</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',sans-serif;background:#f0f2f5;height:100vh;display:flex;flex-direction:column}
header{background:#1a3a5c;color:white;padding:16px 24px;display:flex;align-items:center;gap:12px}
header h1{font-size:17px;font-weight:500}
header span{font-size:12px;opacity:0.6}
#chat{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:12px}
.msg{max-width:75%;padding:12px 16px;border-radius:12px;font-size:14px;line-height:1.6}
.msg.user{background:#1a3a5c;color:white;align-self:flex-end;border-bottom-right-radius:3px}
.msg.bot{background:white;color:#1a1a1a;align-self:flex-start;border-bottom-left-radius:3px;box-shadow:0 1px 3px rgba(0,0,0,0.08)}
.msg.bot .fuentes{margin-top:8px;font-size:11px;color:#888;border-top:1px solid #eee;padding-top:6px}
#input-area{background:white;border-top:1px solid #e0e0e0;padding:16px 20px;display:flex;gap:10px}
#input{flex:1;padding:10px 14px;border:1px solid #ddd;border-radius:8px;font-size:14px;outline:none}
#input:focus{border-color:#1a3a5c}
button{padding:10px 20px;background:#1a3a5c;color:white;border:none;border-radius:8px;cursor:pointer;font-size:14px;transition:background 0.15s}
button:hover{background:#0f2540}
button:disabled{background:#ccc;cursor:default}
.typing{opacity:0.5;font-style:italic}
</style>
</head>
<body>
<header>
  <div>
    <h1>Tutor EDU046 — Investigación de Mercados</h1>
    <span>Respondo solo desde el corpus del curso · 181 nodos semánticos</span>
  </div>
</header>
<div id="chat">
  <div class="msg bot">Hola. Soy el tutor del curso <strong>EDU046 Investigación de Mercados</strong>. Puedes preguntarme sobre cualquier tema del programa — respondo usando el corpus del curso. ¿Qué quieres explorar?</div>
</div>
<div id="input-area">
  <input id="input" placeholder="Escribe tu pregunta..." onkeydown="if(event.key==='Enter')enviar()">
  <button id="btn" onclick="enviar()">Enviar</button>
</div>
<script>
let historial = [];

async function enviar(){
  const input = document.getElementById('input');
  const btn   = document.getElementById('btn');
  const msg   = input.value.trim();
  if(!msg) return;

  agregarMensaje('user', msg);
  input.value = '';
  btn.disabled = true;

  const typing = agregarMensaje('bot', '...', true);

  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({mensaje: msg, historial})
    });
    const data = await res.json();
    typing.remove();

    const div = agregarMensaje('bot', data.respuesta);
    if(data.fuentes && data.fuentes.length){
      const f = document.createElement('div');
      f.className = 'fuentes';
      f.textContent = '📚 ' + data.fuentes.join(' · ');
      div.appendChild(f);
    }

    historial.push({role:'user', content: msg});
    historial.push({role:'assistant', content: data.respuesta});
    if(historial.length > 20) historial = historial.slice(-20);

  } catch(e) {
    typing.remove();
    agregarMensaje('bot', 'Error al conectar con el servidor.');
  }
  btn.disabled = false;
  input.focus();
}

function agregarMensaje(rol, texto, typing=false){
  const chat = document.getElementById('chat');
  const div  = document.createElement('div');
  div.className = 'msg ' + rol + (typing?' typing':'');
  div.textContent = texto;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}
</script>
</body>
</html>"""


@app.post("/chat")
async def chat(data: Pregunta):
    nodos = buscar_nodos(data.mensaje)

    if not nodos:
        contexto = "No encontré nodos específicos para esta pregunta en el corpus."
    else:
        contexto = "\n\n".join([
            f"[{n['fuente']}]\n{n['proposicion']}\n{n['texto']}"
            for n in nodos
        ])

    fuentes = list(dict.fromkeys([n['fuente'] for n in nodos]))

    system_prompt = """Eres un tutor socrático del curso EDU046 Investigación de Mercados.

REGLAS:
1. Responde SOLO usando el contexto del RAG proporcionado. No uses conocimiento externo.
2. Usa el método socrático: guía con preguntas que lleven al estudiante a descubrir la respuesta.
3. Si el estudiante responde bien, confirma y profundiza con otra pregunta.
4. Si el estudiante se desvía, redirige suavemente hacia el corpus.
5. Cita el concepto o tema fuente cuando sea relevante.
6. Respuestas concisas — máximo 150 palabras.
7. Si la pregunta no tiene respuesta en el corpus, dilo honestamente."""

    messages = [{"role": "system", "content": system_prompt}]

    # Historial previo
    for h in data.historial[-10:]:
        messages.append(h)

    messages.append({
        "role": "user",
        "content": f"CONTEXTO DEL RAG:\n{contexto}\n\nPREGUNTA DEL ESTUDIANTE:\n{data.mensaje}"
    })

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=400,
            temperature=0.4,
        )
        respuesta = response.choices[0].message.content.strip()
        return {"respuesta": respuesta, "fuentes": fuentes}
    except Exception as e:
        return {"respuesta": f"Error: {str(e)}", "fuentes": []}


@app.get("/health")
def health():
    return {"status": "ok", "nodos": len(NODOS)}
