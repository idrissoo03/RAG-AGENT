"""
Agent LLM avec :
  - un outil RAG (recherche dans les documents indexés via rag.py)
  - un outil calculatrice
  - un outil "sub-agent" de synthèse : appelle le LLM une seconde fois
    avec un prompt dédié pour résumer un texte long (illustre un pattern
    multi-agent simple : agent orchestrateur -> sous-agent spécialisé)

Nécessite une clé API Groq (gratuite) dans un fichier .env :
    GROQ_API_KEY=gsk_xxx
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

from rag import get_vectorstore, PERSIST_DIR

load_dotenv()

LLM_MODEL ="openai/gpt-oss-20b"


def _make_llm(temperature=0):
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=temperature,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
    )

# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------

@tool
def search_documents(query: str) -> str:
    """Recherche des informations pertinentes dans les documents indexés
    (notes de cours, rapports, etc.). Utilise cet outil pour toute question
    portant sur le contenu spécifique des documents ingérés."""
    if not PERSIST_DIR.exists():
        return "Aucun index disponible. Lance d'abord `python rag.py` pour indexer des documents."
    vectordb = get_vectorstore()
    results = vectordb.similarity_search(query, k=4)
    if not results:
        return "Aucun passage pertinent trouvé."
    return "\n\n---\n\n".join(
        f"[Source: {r.metadata.get('source', 'inconnue')}]\n{r.page_content}" for r in results
    )


@tool
def calculator(expression: str) -> str:
    """Évalue une expression mathématique simple, ex: '12 * (4 + 7) / 2'."""
    import numexpr
    try:
        result = numexpr.evaluate(expression).item()
        return str(result)
    except Exception as exc:
        return f"Erreur de calcul: {exc}"


@tool
def summarize_text(text: str) -> str:
    """Sous-agent de synthèse : condense un texte long en un résumé clair
    et structuré. Utilise cet outil quand le contexte récupéré (recherche
    documentaire) est trop long pour être présenté tel quel."""
    llm = _make_llm(temperature=0.0)
    prompt = (
        "Tu es un agent spécialisé dans la synthèse. Résume le texte suivant "
        "en 4 à 6 puces claires et concises, en français:\n\n" + text
    )
    return llm.invoke(prompt).content


TOOLS = [search_documents, calculator, summarize_text]

SYSTEM_PROMPT = """Tu es un assistant IA qui aide un étudiant ingénieur.
Tu as accès à plusieurs outils : recherche documentaire (RAG), calculatrice,
et un sous-agent de synthèse. Utilise-les quand c'est pertinent plutôt que
de deviner. Réponds toujours en français, de façon claire et concise."""


def build_agent_executor() -> AgentExecutor:
    llm = _make_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
    agent = create_tool_calling_agent(llm, TOOLS, prompt)
    return AgentExecutor(agent=agent, tools=TOOLS, verbose=True)


if __name__ == "__main__":
    executor = build_agent_executor()
    print("Agent prêt. Tape 'exit' pour quitter.\n")
    history = []
    while True:
        user_input = input("Toi: ")
        if user_input.strip().lower() in ("exit", "quit"):
            break
        response = executor.invoke({"input": user_input, "chat_history": history})
        print(f"\nAgent: {response['output']}\n")
        history.append(("human", user_input))
        history.append(("ai", response["output"]))
