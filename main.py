"""
LangGraph + browser_use example: NYTimes authentication and account settings reader.

This script orchestrates a browser automation workflow using LangGraph to:
1. Prompt the user for NYTimes credentials
2. Navigate to nytimes.com and authenticate
3. Navigate to account settings
4. Extract and display account information
"""

import asyncio
import getpass
from typing import TypedDict

from langgraph.graph import END, StateGraph

from browser_use import Agent, BrowserProfile, BrowserSession, ChatOpenAI


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class NyTimesState(TypedDict):
    username: str
    password: str
    auth_result: str
    account_settings: str
    error: str


# ---------------------------------------------------------------------------
# Shared resources
# ---------------------------------------------------------------------------

llm = ChatOpenAI(model="gpt-4o")
browser_profile = BrowserProfile(headless=False, keep_alive=True)
browser_session = BrowserSession(browser_profile=browser_profile)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

async def get_credentials(state: NyTimesState) -> dict:
    """Prompt the user for their NYTimes credentials."""
    username = input("Enter your NYTimes email: ")
    password = getpass.getpass("Enter your NYTimes password: ")
    return {"username": username, "password": password}


async def authenticate(state: NyTimesState) -> dict:
    """Navigate to NYTimes and log in using sensitive_data placeholders."""
    task = (
        "Go to https://www.nytimes.com. "
        "Find and click the login button. "
        "Enter the email <secret>username</secret> and password <secret>password</secret>. "
        "Submit the login form and wait until you are logged in. "
        "If there is a CAPTCHA or two-factor prompt, wait for the user to complete it."
    )
    try:
        agent = Agent(
            task=task,
            llm=llm,
            browser_session=browser_session,
            sensitive_data={"username": state["username"], "password": state["password"]},
        )
        result = await agent.run()
        return {"auth_result": str(result)}
    except Exception as e:
        return {"error": f"Authentication failed: {e}"}


async def read_account_settings(state: NyTimesState) -> dict:
    """Navigate to the NYTimes account settings page and read all settings."""
    task = (
        "You are already logged into nytimes.com. "
        "Navigate to the account settings page. You can try: "
        "1. Click on your profile icon or account menu in the top right. "
        "2. Look for 'Account' or 'Settings' in the menu. "
        "3. Or go directly to https://myaccount.nytimes.com/seg/ . "
        "Once on the account/settings page, read ALL visible account information "
        "including: name, email, subscription details, plan type, billing info, "
        "and any other account details shown. "
        "Return a complete summary of everything you see on the page."
    )
    try:
        agent = Agent(task=task, llm=llm, browser_session=browser_session)
        result = await agent.run()
        return {"account_settings": str(result)}
    except Exception as e:
        return {"error": f"Failed to read account settings: {e}"}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def check_auth(state: NyTimesState) -> str:
    if state.get("error"):
        return "error"
    return "continue"


def check_settings(state: NyTimesState) -> str:
    if state.get("error"):
        return "error"
    return "done"


async def handle_error(state: NyTimesState) -> dict:
    print(f"\n--- ERROR ---\n{state['error']}\n")
    return state


async def display_results(state: NyTimesState) -> dict:
    settings = state.get("account_settings", "No settings retrieved.")
    print("\n\n")
    print("#" * 60)
    print("#" * 60)
    print("##                                                        ##")
    print("##            NYTIMES ACCOUNT SETTINGS                    ##")
    print("##                                                        ##")
    print("#" * 60)
    print("#" * 60)
    print()
    print(settings)
    print()
    print("#" * 60)
    print("#" * 60)
    print("\n\n")
    return state


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    workflow = StateGraph(NyTimesState)

    workflow.add_node("get_credentials", get_credentials)
    workflow.add_node("authenticate", authenticate)
    workflow.add_node("read_settings", read_account_settings)
    workflow.add_node("display_results", display_results)
    workflow.add_node("handle_error", handle_error)

    workflow.set_entry_point("get_credentials")

    workflow.add_edge("get_credentials", "authenticate")
    workflow.add_conditional_edges(
        "authenticate",
        check_auth,
        {"continue": "read_settings", "error": "handle_error"},
    )
    workflow.add_conditional_edges(
        "read_settings",
        check_settings,
        {"done": "display_results", "error": "handle_error"},
    )
    workflow.add_edge("display_results", END)
    workflow.add_edge("handle_error", END)

    return workflow.compile()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    print("NYTimes Account Settings Reader")
    print("-" * 40)

    graph = build_graph()
    initial_state: NyTimesState = {
        "username": "",
        "password": "",
        "auth_result": "",
        "account_settings": "",
        "error": "",
    }

    result = await graph.ainvoke(initial_state)

    await browser_session.stop()

    if result.get("account_settings"):
        print("Done! Account settings were retrieved successfully.")
    else:
        print("Finished with errors. Check the output above.")


if __name__ == "__main__":
    asyncio.run(main())
