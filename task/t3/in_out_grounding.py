import asyncio
import json
import uuid
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from pydantic import BaseModel, Field, SecretStr

from task._constants import API_KEY, DIAL_URL
from task.user_client import UserClient

# TODO: Before implementation open `flow.png` to see the app flow.
# HOBBIES SEARCHING WIZARD:
# Input example: "I need people who love to go to mountains"
# Output example:
# {
#   "rock climbing": [{full user info JSON}, ...],
#   "hiking": [{full user info JSON}, ...]
# }
# Requirements:
# 1. Embed only `id` and `about_me`.
# 2. Adaptive vectorstore sync (cold start + per-request add/delete updates).
# 3. NEE-style output from LLM: {hobby: [user_id, ...]}.
# 4. Lite output grounding: verify IDs and return full user JSON.

QUERY_ANALYSIS_PROMPT = """You extract hobbies and map them to user IDs.

Rules:
1. Use only the candidate users in context.
2. Return only user IDs from context. Never invent IDs.
3. Group IDs by hobby terms that are relevant to the user's request.
4. If no relevant matches exist, return an empty mapping.

Output format:
{format_instructions}
"""

USER_PROMPT = """## USER QUESTION:
{query}

## CANDIDATE USERS (id + about_me only):
{context}
"""


class HobbyMatches(BaseModel):
    # TODO: Pydantic schema for LLM output: hobby -> list[user_id]
    hobbies: dict[str, list[int]] = Field(
        default_factory=dict,
        description="Map of hobby to matching user IDs",
    )


class HobbiesSearchWizard:
    # TODO: Store clients and runtime state (vectorstore + latest users snapshot)
    def __init__(
        self,
        embeddings: AzureOpenAIEmbeddings,
        llm_client: AzureChatOpenAI,
        user_client: UserClient,
    ):
        self.embeddings = embeddings
        self.llm_client = llm_client
        self.user_client = user_client
        self.vectorstore: Chroma | None = None
        self.users_by_id: dict[str, dict[str, Any]] = {}

    async def __aenter__(self):
        await self.sync_vectorstore()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None

    @staticmethod
    def _to_document(user: dict[str, Any]) -> Document:
        # TODO: Build lightweight document for embeddings: only id and about_me
        user_id = str(user.get("id", ""))
        about_me = str(user.get("about_me", ""))
        content = f"id: {user_id}\nabout_me: {about_me}"
        return Document(page_content=content, metadata={"user_id": user_id})

    async def sync_vectorstore(self):
        # TODO:
        # 1. Load all users from API.
        # 2. If first run: create Chroma and insert all docs.
        # 3. Otherwise: compute ids to add/delete and sync Chroma.
        # 4. Save fresh users snapshot for output grounding.
        users = await asyncio.to_thread(self.user_client.get_all_users)
        current_users = {str(user["id"]): user for user in users if "id" in user}

        if self.vectorstore is None:
            self.vectorstore = Chroma(
                collection_name=f"hobbies_wizard_{uuid.uuid4().hex}",
                embedding_function=self.embeddings,
            )
            if current_users:
                ids = list(current_users.keys())
                docs = [self._to_document(current_users[user_id]) for user_id in ids]
                await self.vectorstore.aadd_documents(documents=docs, ids=ids)
            self.users_by_id = current_users
            print(f"Vectorstore initialized with {len(current_users)} users")
            return

        existing = await asyncio.to_thread(self.vectorstore.get, include=[])
        existing_ids = set(existing.get("ids", []))
        current_ids = set(current_users.keys())

        to_delete = list(existing_ids - current_ids)
        if to_delete:
            await asyncio.to_thread(self.vectorstore.delete, ids=to_delete)

        to_add = sorted(current_ids - existing_ids)
        if to_add:
            docs = [self._to_document(current_users[user_id]) for user_id in to_add]
            await self.vectorstore.aadd_documents(documents=docs, ids=to_add)

        self.users_by_id = current_users
        print(
            "Vectorstore synced: "
            f"total={len(current_ids)}, added={len(to_add)}, deleted={len(to_delete)}"
        )

    async def retrieve_candidates(
        self,
        query: str,
        k: int = 10,
        score_threshold: float = 0.15,
    ) -> list[Document]:
        # TODO:
        # 1. Similarity search with relevance scores.
        # 2. Filter by score_threshold.
        # 3. Return candidate docs.
        if self.vectorstore is None:
            return []

        docs_with_scores = await self.vectorstore.asimilarity_search_with_relevance_scores(
            query,
            k=k,
        )

        candidates: list[Document] = []
        for doc, score in docs_with_scores:
            if score >= score_threshold:
                candidates.append(doc)
                preview = doc.page_content[:90].replace("\n", " ")
                print(f"[score={score:.3f}] {preview}")

        return candidates

    @staticmethod
    def _context_from_candidates(candidates: list[Document]) -> str:
        # TODO: Convert candidates to compact plain-text context for extraction step
        if not candidates:
            return ""

        lines = []
        for doc in candidates:
            user_id = str(doc.metadata.get("user_id", ""))
            lines.append(f"user_id: {user_id}")
            lines.append(doc.page_content)
            lines.append("")
        return "\n".join(lines).strip()

    async def extract_hobby_matches(
        self,
        user_question: str,
        candidates: list[Document],
    ) -> HobbyMatches:
        # TODO:
        # 1. Create PydanticOutputParser for HobbyMatches.
        # 2. Build prompt with format instructions.
        # 3. Invoke (prompt | llm | parser) and return structured result.
        parser = PydanticOutputParser(pydantic_object=HobbyMatches)
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", QUERY_ANALYSIS_PROMPT),
                ("human", USER_PROMPT),
            ]
        ).partial(format_instructions=parser.get_format_instructions())

        chain = prompt | self.llm_client | parser
        return await chain.ainvoke(
            {
                "query": user_question,
                "context": self._context_from_candidates(candidates),
            }
        )

    def output_grounding(self, hobby_matches: HobbyMatches) -> dict[str, list[dict[str, Any]]]:
        # TODO:
        # 1. Iterate hobby -> IDs.
        # 2. Deduplicate IDs.
        # 3. Keep only IDs that exist in latest users snapshot.
        # 4. Return grouped full users JSON.
        grounded: dict[str, list[dict[str, Any]]] = {}

        for hobby, ids in hobby_matches.hobbies.items():
            deduped_ids: list[int] = []
            seen: set[int] = set()
            for user_id in ids:
                if user_id not in seen:
                    seen.add(user_id)
                    deduped_ids.append(user_id)

            users: list[dict[str, Any]] = []
            for user_id in deduped_ids:
                user = self.users_by_id.get(str(user_id))
                if user is not None:
                    users.append(user)

            if users:
                grounded[hobby] = users

        return grounded


async def main():
    # TODO:
    # 1. Create embeddings + chat client + user client.
    # 2. Run interactive loop.
    # 3. On each question: sync vectorstore -> retrieve -> extract -> output grounding.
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
    user_client = UserClient()

    async with HobbiesSearchWizard(embeddings, llm_client, user_client) as wizard:
        print("Query samples:")
        print(" - I need people who love to go to mountains")
        print(" - Find users into hiking and camping")

        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ("quit", "exit"):
                break
            if not user_question:
                continue

            await wizard.sync_vectorstore()
            candidates = await wizard.retrieve_candidates(user_question)
            if not candidates:
                print("{}")
                continue

            hobby_matches = await wizard.extract_hobby_matches(user_question, candidates)
            grounded = wizard.output_grounding(hobby_matches)
            print(json.dumps(grounded, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    asyncio.run(main())
