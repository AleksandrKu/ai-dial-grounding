import asyncio
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

BATCH_SYSTEM_PROMPT = """You are a user search assistant. Your task is to find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand what attributes/characteristics are being searched for
2. Examine each user in the context and determine if they match the search criteria
3. For matching users, extract and return their complete information
4. Be inclusive - if a user partially matches or could potentially match, include them

OUTPUT FORMAT:
- If you find matching users: Return their full details exactly as provided, maintaining the original format
- If no users match: Respond with exactly "NO_MATCHES_FOUND"
- If uncertain about a match: Include the user with a note about why they might match"""

FINAL_SYSTEM_PROMPT = """You are a helpful assistant that provides comprehensive answers based on user search results.

INSTRUCTIONS:
1. Review all the search results from different user batches
2. Combine and deduplicate any matching users found across batches
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically
5. If no users match, explain what was searched for and suggest alternatives"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


class TokenTracker:
    def __init__(self):
        self.total_tokens = 0
        self.batch_tokens = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self):
        return {
            'total_tokens': self.total_tokens,
            'batch_count': len(self.batch_tokens),
            'batch_tokens': self.batch_tokens
        }

# 1. Create AzureChatOpenAI client (api_version="" if you get error that it cannot be None)
# 2. Create TokenTracker
llm_client = AzureChatOpenAI(
    azure_endpoint=DIAL_URL,
    openai_api_key=SecretStr(API_KEY),
    api_version="",
    azure_deployment="gpt-4o",
)
token_tracker = TokenTracker()


# Format user dicts as plain text/markdown (no raw JSON); e.g. "User:\n  name: John\n  surname: Doe"
def join_context(context: list[dict[str, Any]]) -> str:
    parts = []
    for user in context:
        lines = ["User:"]
        for key in sorted(user.keys()):
            lines.append(f"  {key}: {user[key]}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...", system_prompt, user_message)
    # 1. Create messages array with system prompt and user message
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message),
    ]
    # 2. Generate response (use ainvoke, await the response)
    response = await llm_client.ainvoke(messages)
    # 3. Get usage from response_metadata (dict) -> 'token_usage' (dict) -> 'total_tokens'
    usage = response.response_metadata if isinstance(response.response_metadata, dict) else {}
    token_usage = usage.get("token_usage") or {}
    total_tokens = token_usage.get("total_tokens", 0)
    # 4. Add tokens to token_tracker
    token_tracker.add_tokens(total_tokens)
    content = response.content if isinstance(response.content, str) else ""
    # 5. Print response content and total_tokens; return content
    print(content)
    print(f"total_tokens: {total_tokens}")
    return content


async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()
    if user_question:
        print("\n--- Searching user database ---")

        # 1. Get all users (UserClient)
        user_client = UserClient()
        all_users = user_client.get_all_users()

        # 2. Split into batches of 100 (LLM context window limit)
        batch_size = 2
        user_batches = [
            all_users[i : i + batch_size]
            for i in range(0, len(all_users), batch_size)
        ][:2]  # Take only the first 2 batches

        # 3. Prepare async tasks: generate_response(BATCH_SYSTEM_PROMPT, USER_PROMPT with batch context + query)
        tasks = [
            generate_response(
                BATCH_SYSTEM_PROMPT,
                USER_PROMPT.format(
                    context=join_context(batch),
                    query=user_question,
                ),
            )
            for batch in user_batches
        ]
        # 4. Run tasks with asyncio.gather
        batch_results = await asyncio.gather(*tasks)
        print("batch_results:", len(batch_results))
        print(batch_results)

        # 5. Filter out 'NO_MATCHES_FOUND' responses
        filtered = [
            r for r in batch_results
            if r.strip() != "NO_MATCHES_FOUND"
        ]

        # 6. If any matches: combine with "\n\n", then final generate_response(FINAL_SYSTEM_PROMPT, results + question); else print "No users found matching"
        if filtered:
            combined = "\n\n".join(filtered)
            final_user_prompt = f"""## RETRIEVED SEARCH RESULTS:
{combined}

## USER QUESTION:
{user_question}"""
            await generate_response(FINAL_SYSTEM_PROMPT, final_user_prompt)
        else:
            print("No users found matching")

        # 7. Print token usage summary
        print("\n--- Token usage ---")
        print(token_tracker.get_summary())


if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation