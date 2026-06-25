# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.workflow import Workflow
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.agents.context import Context
from google.genai import types
from pydantic import BaseModel, Field

import os
import google.auth

project_id = "mock-project-id"
try:
    _, project_id = google.auth.default()
except Exception:
    pass

os.environ["GOOGLE_CLOUD_PROJECT"] = os.environ.get(
    "GOOGLE_CLOUD_PROJECT", project_id or "mock-project-id"
)
os.environ["GOOGLE_CLOUD_LOCATION"] = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")

# Determine if we should use Vertex AI.
# If GOOGLE_GENAI_USE_VERTEXAI is not explicitly set, we default to:
# - False (AI Studio) if GOOGLE_API_KEY or GEMINI_API_KEY is present
# - True (Vertex AI) otherwise
use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI")
if use_vertex is None:
    if "GOOGLE_API_KEY" in os.environ or "GEMINI_API_KEY" in os.environ:
        use_vertex = "False"
    else:
        use_vertex = "True"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = use_vertex


# Define classification schema
class Classification(BaseModel):
    is_shipping_related: bool = Field(
        description="True if the user query is related to shipping (rates, tracking, delivery, returns), False otherwise."
    )


# Print matching env variables to debug
print("DEBUG ENV:")
for k, v in os.environ.items():
    if any(x in k.upper() for x in ["GOOGLE", "GEMINI", "VERTEX", "API"]):
        print(
            f"  {k} = {'[REDACTED]' if 'KEY' in k.upper() or 'TOKEN' in k.upper() else v}"
        )


# 1. Node to extract query and save to state
def save_query(ctx: Context, node_input: types.Content | str) -> Event:
    # Extract query text
    query_text = ""
    if isinstance(node_input, str):
        query_text = node_input
    elif node_input and hasattr(node_input, "parts") and node_input.parts:
        query_text = "".join([p.text for p in node_input.parts if p.text is not None])

    # Return query_text and set in state
    return Event(
        output=query_text, actions=EventActions(state_delta={"user_query": query_text})
    )


# 2. Classifier agent node
classifier = LlmAgent(
    name="classifier",
    model=Gemini(
        model="gemini-2.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""Classify whether the user query is related to shipping (rates, tracking, delivery, returns) or unrelated.
    Provide the output in the requested Classification schema, setting is_shipping_related to True or False.""",
    output_schema=Classification,
)


# 3. Router node
def router(ctx: Context, node_input: dict) -> Event:
    is_related = node_input.get("is_shipping_related", False)
    user_query = ctx.state.get("user_query", "")

    if is_related:
        return Event(output=user_query, actions=EventActions(route="shipping"))
    else:
        return Event(output=user_query, actions=EventActions(route="unrelated"))


# 4. Shipping FAQ agent node
shipping_faq_agent = LlmAgent(
    name="shipping_faq_agent",
    model=Gemini(
        model="gemini-2.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are a helpful customer support representative for a shipping company.
Your goal is to answer customer questions about shipping rates, tracking, delivery, and returns.

Use the following FAQ information to answer queries:
- Rates: Standard is $5.99, Express is $14.99, Overnight is $29.99. Free shipping on orders over $50.
- Tracking: Package tracking is available on our website. Customers need their tracking number.
- Delivery: Standard delivery takes 3-5 business days. Express takes 1-2 business days.
- Returns: We offer a 30-day return policy. Items must be in original condition. Return shipping is free using pre-paid labels.

If the user asks for tracking status, ask for their tracking number if they haven't provided one. If they have provided a tracking number, simulate a successful tracking search and tell them their package is in transit and scheduled for delivery tomorrow.""",
)


# 5. Polite decline node
def decline_node(node_input: str):
    decline_msg = "I'm sorry, I can only answer shipping-related questions (such as rates, tracking, delivery, or returns)."
    yield Event(
        content=types.Content(
            role="model", parts=[types.Part.from_text(text=decline_msg)]
        )
    )
    yield Event(output=decline_msg)


# Build the workflow
root_agent = Workflow(
    name="customer_support_workflow",
    edges=[
        ("START", save_query),
        (save_query, classifier),
        (classifier, router),
        (router, {"shipping": shipping_faq_agent, "unrelated": decline_node}),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
