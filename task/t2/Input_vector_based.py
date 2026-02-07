import asyncio
from typing import Any
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from pydantic import SecretStr
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

# TODO: Before implementation open the `vector_based_grounding.png` to see the flow of app

# TODO: System prompt - explain that user message has RAG context (retrieved by question) and user question; LLM answers from context
SYSTEM_PROMPT = """You are a RAG-powered assistant. The user message contains:
1. RETRIEVED CONTEXT - documents retrieved based on the user's question.
2. USER QUESTION - the actual question.

Answer the user question using ONLY the provided context. If the context does not contain relevant information, say so. Be concise and cite the context when possible."""

# TODO: User prompt - retrieved context and user question
USER_PROMPT = """## RETRIEVED CONTEXT:
{context}

## USER QUESTION:
{query}"""


# Prepare context from user dict in the same way as in no_grounding.py join_context (plain string, no raw JSON)
def format_user_document(user: dict[str, Any]) -> str:
    lines = ["User:"]
    for key in sorted(user.keys()):
        lines.append(f"  {key}: {user[key]}")
    return "\n".join(lines)


class UserRAG:
    def __init__(self, embeddings: AzureOpenAIEmbeddings, llm_client: AzureChatOpenAI):
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.vectorstore = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        # 1. Get all users (use UserClient)
        user_client = UserClient()
        all_users = user_client.get_all_users()
        # 2. Prepare array of Documents where page_content is format_user_document(user)
        documents = [
            Document(page_content=format_user_document(user))
            for user in all_users
        ]
        # 3. Call _create_vectorstore_with_batching (async) and set self.vectorstore
        self.vectorstore = await self._create_vectorstore_with_batching(documents)
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _create_vectorstore_with_batching(self, documents: list[Document], batch_size: int = 100):
        # 1. Split all documents on batches (100 documents in 1 batch). Embedding models have limited context window
        batches = [
            documents[i : i + batch_size]
            for i in range(0, len(documents), batch_size)
        ]
        # 2. Create tasks that build FAISS vector stores from each document batch (FAISS.afrom_documents)
        tasks = [
            FAISS.afrom_documents(batch, self.embeddings)
            for batch in batches
        ]
        # 3. Gather tasks with asyncio
        stores = await asyncio.gather(*tasks)
        # 4. Create final_vectorstore by merging all vector stores (merge_from)
        final_vectorstore = stores[0]
        for store in stores[1:]:
            final_vectorstore.merge_from(store)
        return final_vectorstore

    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        # 1. Similarity search: similarity_search_with_relevance_scores
        docs_with_scores = await asyncio.to_thread(
            self.vectorstore.similarity_search_with_relevance_scores,
            query,
            k=k,
        )
        # 2. context_parts list to collect content
        context_parts = []
        # 3. Iterate (doc, relevance_score): add page_content to context_parts, print score and content
        for doc, relevance_score in docs_with_scores:
            if relevance_score < score:
                continue
            context_parts.append(doc.page_content)
            preview = doc.page_content[:80] + "..." if len(doc.page_content) > 80 else doc.page_content
            print(f"[score={relevance_score:.4f}] {preview}")
        # 4. Return joined context_parts with \n\n
        return "\n\n".join(context_parts)

    # Augment USER_PROMPT via format with context and query
    def augment_prompt(self, query: str, context: str) -> str:
        return USER_PROMPT.format(context=context, query=query)

    # 1. Messages: system prompt + user prompt. 2. Generate response (invoke). 3. Return response content
    def generate_answer(self, augmented_prompt: str) -> str:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=augmented_prompt),
        ]
        response = self.llm_client.invoke(messages)
        return response.content if isinstance(response.content, str) else ""


async def main():
    # 1. Create AzureOpenAIEmbeddings (embedding model text-embedding-3-small-1, dimensions 384)
    # 2. Create AzureChatOpenAI
    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=DIAL_URL,
        openai_api_key=SecretStr(API_KEY),
        api_version="",
        azure_deployment="text-embedding-3-small-1",
        dimensions=384,
    )
    llm_client = AzureChatOpenAI(
        azure_endpoint=DIAL_URL,
        openai_api_key=SecretStr(API_KEY),
        api_version="",
        azure_deployment="gpt-4o",
    )

    async with UserRAG(embeddings, llm_client) as rag:
        print("Query samples:")
        print(" - I need user emails that filled with hiking and psychology")
        print(" - Who is John?")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ("quit", "exit"):
                break
            if not user_question:
                continue
            # 1. Retrieve context. 2. Augment prompt. 3. Generate answer and print
            context = await rag.retrieve_context(user_question)
            augmented = rag.augment_prompt(user_question, context)
            answer = rag.generate_answer(augmented)
            print(answer)


asyncio.run(main())

# The problems with Vector based Grounding approach are:
#   - In current solution we fetched all users once, prepared Vector store (Embed takes money) but we didn't play
#     around the point that new users added and deleted every 5 minutes. (Actually, it can be fixed, we can create once
#     Vector store and with new request we will fetch all the users, compare new and deleted with version in Vector
#     store and delete the data about deleted users and add new users).
#   - Limit with top_k (we can set up to 100, but what if the real number of similarity search 100+?)
#   - With some requests works not so perfectly. (Here we can play and add extra chain with LLM that will refactor the
#     user question in a way that will help for Vector search, but it is also not okay in the point that we have
#     changed original user question).
#   - Need to play with balance between top_k and score_threshold
# Benefits are:
#   - Similarity search by context
#   - Any input can be used for search
#   - Costs reduce