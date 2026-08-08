# Assistant IA — RAG + Agent à outils

Assistant conversationnel qui combine **RAG** (recherche documentaire), un **agent LLM à
outils** (tool-calling) et une orchestration **multi-agent** simple, exposé via une API
REST et une interface de chat.

Projet réalisé pour renforcer une candidature à un second stage (Amsys Consulting —
réf. IA / Dev), en complément de projets plus orientés développement full-stack
(QartNET, application de supervision de livraisons).

---

## 1. Objectif du projet

Un LLM seul a deux limites : il ne connaît que ce qu'il a appris à l'entraînement, et il ne
peut pas *agir* (calculer, chercher, déléguer). Ce projet répond aux deux :

- **RAG** : donne au LLM accès à des documents externes (ici, des notes de cours PDF) qu'il
  n'a jamais vus à l'entraînement.
- **Agent à outils** : au lieu de répondre directement, le LLM peut choisir d'appeler des
  outils (recherche documentaire, calculatrice, ou un second LLM spécialisé) avant de
  formuler sa réponse finale.

Ce sont les deux briques centrales de la plupart des produits "IA générative" actuels
(assistants d'entreprise, copilotes, chatbots sur base documentaire).

---

## 2. Architecture

```mermaid
flowchart TD
    U["Utilisateur"] -->|"tape un message"| FE["Frontend\nindex.html"]
    FE -->|"POST /chat\n{ message }"| API["FastAPI\nmain.py"]
    API --> AG["AgentExecutor (LangChain)\nagent.py — LLM: Groq / Llama 3.3"]

    AG -->|"décide d'appeler"| T1["Outil: search_documents\n(RAG)"]
    AG -->|"décide d'appeler"| T2["Outil: calculator\n(numexpr)"]
    AG -->|"décide de déléguer"| T3["Sous-agent: summarize_text\n(2e appel LLM spécialisé)"]

    T1 --> VS[("ChromaDB\nvector store")]
    VS -->|"recherche par similarité"| EMB["Embeddings locaux\nall-MiniLM-L6-v2"]
    DOC["Documents sources\nPDF / txt / md (data/)"] -.->|"ingestion offline\nrag.py"| EMB
    EMB -.-> VS

    T1 --> AG
    T2 --> AG
    T3 --> AG

    AG -->|"réponse finale (Markdown/LaTeX)"| API
    API -->|"{ reply }"| FE
    FE -->|"rendu via marked.js + KaTeX"| U

    classDef store fill:#232733,stroke:#5b8def,color:#e8eaed;
    classDef tool fill:#171a21,stroke:#5b8def,color:#e8eaed;
    class VS,EMB,DOC store;
    class T1,T2,T3 tool;
```

**Flux d'une requête :**

1. L'utilisateur tape un message dans le chat (`frontend/index.html`)
2. Le frontend envoie `POST /chat` à l'API FastAPI
3. L'API transmet le message à l'`AgentExecutor` (LangChain)
4. Le LLM analyse la question et décide, seul, s'il doit appeler un ou plusieurs outils
   (il peut aussi ne rien appeler et répondre directement)
5. Si `search_documents` est appelé → recherche vectorielle dans ChromaDB → chunks pertinents
   renvoyés au LLM
6. Si le contexte est long, le LLM peut déléguer un résumé à `summarize_text` (sous-agent)
7. Le LLM formule la réponse finale en Markdown, renvoyée telle quelle à l'API puis au frontend
8. Le frontend rend le Markdown (+ formules LaTeX) en HTML propre via `marked.js` et `KaTeX`

---

## 3. Composants en détail

### 3.1 Ingestion RAG — `backend/rag.py`

- **Chunking** : découpe les documents en morceaux de ~800 caractères
  (`RecursiveCharacterTextSplitter`) — un LLM ne peut pas ingérer un document entier, et des
  chunks plus petits donnent une recherche plus précise.
- **Embeddings** : `sentence-transformers/all-MiniLM-L6-v2`, un modèle qui tourne **en local**
  (pas d'appel API, pas de coût) et transforme chaque chunk en vecteur de sens.
- **Stockage** : `ChromaDB`, base de données vectorielle persistée sur disque
  (`backend/chroma_db/`).
- Exécuté **une fois** (ou à chaque ajout de document), séparément du serveur API.

### 3.2 Agent LLM — `backend/agent.py`

- **LLM** : Groq (`llama-3.3-70b-versatile`) — gratuit, rapide, compatible tool-calling.
  Interchangeable avec OpenAI/Anthropic en changeant une seule ligne (`ChatGroq` →
  `ChatOpenAI`), grâce à l'abstraction LangChain.
- **Outils exposés au LLM** (chaque docstring Python sert de description à l'outil) :

| Outil | Rôle |
|---|---|
| `search_documents` | Recherche sémantique dans les documents indexés (RAG) |
| `calculator` | Évalue une expression mathématique (via `numexpr`) |
| `summarize_text` | Sous-agent : rappelle le LLM avec un prompt dédié pour condenser un texte long |

- **`create_tool_calling_agent` + `AgentExecutor`** (LangChain) : orchestrent la boucle
  "le LLM propose un appel d'outil → le code Python exécute réellement l'outil → le résultat
  est renvoyé au LLM → jusqu'à ce qu'il ait assez d'informations pour répondre".
- `summarize_text` illustre un pattern **multi-agent** simple : l'agent principal délègue une
  sous-tâche à un second appel LLM spécialisé, plutôt que de tout faire lui-même.

### 3.3 API — `backend/main.py`

- **FastAPI**, un seul endpoint `POST /chat` (+ `GET /health`).
- `CORSMiddleware` : autorise le frontend (fichier local ou serveur séparé) à appeler l'API.
- Historique de conversation gardé en mémoire côté serveur (liste de tuples `(role, message)`)
  pour une mémoire conversationnelle basique au sein d'une session.

### 3.4 Frontend — `frontend/index.html`

- HTML/JS pur, sans build (pas de `npm install`) : un simple `fetch()` vers `/chat`.
- **`marked.js`** : rend le Markdown renvoyé par le LLM (titres, tableaux, listes, code) en HTML.
- **`KaTeX`** : détecte et affiche les formules mathématiques (`\(...\)`, `\[...\]`).
- À servir via un petit serveur HTTP local (`python -m http.server`) plutôt qu'en ouvrant le
  fichier directement, pour éviter les soucis de CORS liés à l'origine `file://`.

---

## 4. Stack technique et justification des choix

| Composant | Choix | Pourquoi |
|---|---|---|
| Orchestration agent | LangChain | Standard de facto, abstraction sur le LLM et les outils |
| LLM | Groq (Llama 3.3 70B) | Gratuit, rapide, bon support du tool-calling |
| Embeddings | HuggingFace (MiniLM, local) | Gratuit, pas de dépendance API pour l'indexation |
| Vector store | ChromaDB | Léger, persistant sur disque, zéro infra à gérer |
| API | FastAPI | Rapide à écrire, typé (Pydantic), standard en production |
| Frontend | HTML/JS vanilla | Zéro friction de setup pour une démo weekend |
| Rendu réponses | marked.js + KaTeX | Le LLM répond en Markdown/LaTeX ; sans ça c'est illisible |

---

## 5. Lancer le projet

```bash
# 1. Backend
cd backend
pip install -r requirements.txt
cp .env.example .env          # colle ta clé Groq (gratuite sur console.groq.com/keys)

# 2. Ajouter des documents dans data/ puis indexer
python rag.py

# 3. Lancer l'API
uvicorn main:app --reload --port 8000

# 4. Frontend (dans un autre terminal)
cd ../frontend
python -m http.server 5500
# puis ouvrir http://localhost:5500
```

---

## 6. Structure du projet

```
ai-agent-weekend/
├── backend/
│   ├── main.py            # API FastAPI (endpoint /chat)
│   ├── agent.py             # Agent LangChain + définition des outils
│   ├── rag.py                 # Ingestion des documents -> index Chroma
│   ├── data/                    # Documents sources à indexer (PDF/txt/md)
│   ├── chroma_db/                 # Index vectoriel généré (non versionné)
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── index.html                   # Interface de chat (Markdown + LaTeX)
└── README.md
```

---

## 7. Limites connues

- Historique de conversation en mémoire (perdu au redémarrage de l'API) — pas de base de
  données de sessions.
- Un seul utilisateur à la fois côté API (pas de gestion multi-session).
- Pas de streaming : la réponse arrive d'un bloc, pas token par token.
- Pas de tests automatisés (à ajouter pour un projet plus abouti : `pytest` sur les outils
  et sur l'endpoint `/chat`).

## 8. Pistes d'amélioration

- Dockeriser (`Dockerfile` + `docker-compose.yml`) pour montrer une compétence DevOps
- Remplacer le frontend HTML par une app Angular (cohérent avec le reste du profil)
- Ajouter un vrai outil de recherche web (API Tavily, plan gratuit)
- Streaming des réponses via Server-Sent Events
- Persister l'historique de conversation en base (SQLite/Postgres)
