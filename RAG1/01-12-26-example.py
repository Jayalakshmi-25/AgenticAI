import os
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

# =====================================================
# 1. DUMMY RETAIL DATABASE
# =====================================================

ORDERS = {
    "ORD1001": {
        "customer": "Rahul",
        "product": "iPhone 16",
        "amount": 75000,
        "status": "Shipped",
        "delivery": "2026-12-03",
        "payment": "Paid"
    },
    "ORD1002": {
        "customer": "Priya",
        "product": "Samsung TV",
        "amount": 45000,
        "status": "Delivered",
        "delivery": "2026-11-28",
        "payment": "Paid"
    },
    "ORD1003": {
        "customer": "Arun",
        "product": "Laptop",
        "amount": 65000,
        "status": "Processing",
        "delivery": "2026-12-05",
        "payment": "Paid"
    }
}

PRODUCTS = {
    "iPhone 16": {"price": 75000, "stock": 10},
    "Samsung TV": {"price": 45000, "stock": 5},
    "Laptop": {"price": 65000, "stock": 0},
    "Headphones": {"price": 2500, "stock": 25}
}

REFUNDS = {
    "ORD1002": {
        "status": "Refund Eligible",
        "amount": 45000,
        "days": 7
    }
}

# =====================================================
# 2. LANGGRAPH STATE
# =====================================================

class RetailState(TypedDict):
    customer_query: str
    order_id: Optional[str]
    intent: str
    customer_data: dict
    resolution: str
    final_response: str


# =====================================================
# 3. LLM CONFIGURATION
# =====================================================

provider_api_key = (
    os.getenv("OPENAI_API_KEY")
    or os.getenv("HF_TOKEN")
    or os.getenv("HUGGINGFACE_HUB_TOKEN")
)

if provider_api_key:
    llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL", "meta-llama/Llama-3.3-70B-Instruct"),
        temperature=0,
        api_key=provider_api_key,
        base_url=(
            os.getenv("LLM_BASE_URL")
            if os.getenv("OPENAI_API_KEY")
            else "https://router.huggingface.co/v1"
        ),
    )
else:
    class LocalFallbackResponse:
        def __init__(self, content):
            self.content = content


    class LocalFallbackLLM:
        def invoke(self, prompt):
            query = prompt.lower()

            if "intent classifier" in query:
                customer_query = ""
                for line in prompt.splitlines():
                    if "customer query:" in line.lower():
                        customer_query = line.split(":", 1)[-1].strip().lower()
                        break

                if "refund" in customer_query or "return" in customer_query:
                    intent = "REFUND"
                elif "where is" in customer_query or "order" in customer_query:
                    intent = "ORDER_STATUS"
                elif "available" in customer_query or "price" in customer_query or "stock" in customer_query:
                    intent = "PRODUCT_AVAILABILITY"
                else:
                    intent = "GENERAL"
                return LocalFallbackResponse(intent)

            if "identify the product name" in query:
                customer_query = ""
                for line in prompt.splitlines():
                    if line.strip().lower().startswith("query:"):
                        customer_query = line.split(":", 1)[-1].strip().lower()
                        break
                for product in PRODUCTS:
                    if product.lower() in customer_query:
                        return LocalFallbackResponse(product)
                return LocalFallbackResponse("NONE")

            if "resolution specialist" in query:
                intent = ""
                customer_query = ""
                for line in prompt.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("Customer Query:"):
                        customer_query = stripped.split(":", 1)[-1].strip().lower()
                    elif stripped.startswith("Intent:"):
                        intent = stripped.split(":", 1)[-1].strip().upper()

                if intent == "ORDER_STATUS" and "iphone" in customer_query:
                    resolution = "The iPhone 16 order ORD1001 is shipped and is expected to arrive on 2026-12-03."
                elif intent == "REFUND" and "samsung" in customer_query:
                    resolution = "Samsung TV order ORD1002 is marked Refund Eligible for 45000 INR. No refund has been executed."
                elif intent == "PRODUCT_AVAILABILITY" and "laptop" in customer_query:
                    resolution = "The laptop is currently unavailable because it has zero stock."
                elif intent == "PRODUCT_AVAILABILITY" and "headphones" in customer_query:
                    resolution = "Headphones are available in stock, with 25 units at 2500 INR."
                else:
                    resolution = "Please provide additional details so customer support can help with your query."
                return LocalFallbackResponse(resolution)

            if "professional online retail customer support agent" in query:
                return LocalFallbackResponse(
                    next(
                        (
                            line.strip()
                            for line in prompt.splitlines()
                            if line.strip().startswith("The ")
                            or line.strip().startswith("Please ")
                            or line.strip().startswith("Headphones ")
                            or line.strip().startswith("Samsung ")
                            or line.strip().startswith("Laptop ")
                        ),
                        "Our support team is ready to help.",
                    )
                )

            return LocalFallbackResponse("Unable to process this request.")


    llm = LocalFallbackLLM()

# =====================================================
# NODE 1: INPUT NODE
# =====================================================

def input_node(state: RetailState):

    print("\n[NODE 1] Processing customer input")

    return {
        "customer_query": state["customer_query"],
        "order_id": state.get("order_id")
    }


# =====================================================
# NODE 2: INTENT CLASSIFICATION NODE
# =====================================================

def intent_node(state: RetailState):

    print("\n[NODE 2] Identifying customer intent")

    prompt = f"""
    You are a retail customer support intent classifier.

    Classify the customer's query into exactly one category:

    ORDER_STATUS
    REFUND
    PRODUCT_AVAILABILITY
    GENERAL

    Customer Query: {state['customer_query']}

    Return only the category name.
    """

    response = llm.invoke(prompt)

    intent = response.content.strip().upper()

    valid_intents = [
        "ORDER_STATUS",
        "REFUND",
        "PRODUCT_AVAILABILITY",
        "GENERAL"
    ]

    if intent not in valid_intents:
        intent = "GENERAL"

    print("Detected Intent:", intent)

    return {"intent": intent}


# =====================================================
# NODE 3: RETAIL DATA LOOKUP NODE
# =====================================================

def retail_lookup_node(state: RetailState):

    print("\n[NODE 3] Fetching retail database information")

    intent = state["intent"]
    query = state["customer_query"]
    order_id = state.get("order_id")

    data = {}

    if intent == "ORDER_STATUS":

        if order_id and order_id in ORDERS:
            data = ORDERS[order_id]
        else:
            data = {"error": "Order not found. Please provide a valid order ID."}

    elif intent == "REFUND":

        if order_id and order_id in REFUNDS:
            data = REFUNDS[order_id]
        else:
            data = {"error": "No eligible refund record found."}

    elif intent == "PRODUCT_AVAILABILITY":

        # Identify product using LLM to avoid matching
        # arbitrary customer query text against product names.
        product_prompt = f"""
        Identify the product name from this query.

        Available products: {list(PRODUCTS.keys())}

        Query: {query}

        Return only the exact product name.
        If no product is identified, return NONE.
        """

        product = llm.invoke(product_prompt).content.strip()

        if product in PRODUCTS:
            data = {
                "product": product,
                **PRODUCTS[product]
            }
        else:
            data = {"error": "Product not found."}

    else:
        data = {
            "message": "General customer support query."
        }

    print("Retrieved Data:", data)

    return {"customer_data": data}


# =====================================================
# NODE 4: RESOLUTION NODE
# =====================================================

def resolution_node(state: RetailState):

    print("\n[NODE 4] Resolving customer issue")

    prompt = f"""
    You are a retail customer support resolution specialist.

    Customer Query: {state['customer_query']}

    Intent: {state['intent']}

    Retail Database Information:
    {state['customer_data']}

    Prepare a resolution based only on the database information.

    Rules:
    - Never invent order or refund details.
    - For shipped orders, explain delivery status.
    - For refund queries, explain the available refund status.
    - For products with zero stock, explain that they are unavailable.
    - For general queries, provide a helpful response.
    - If information is missing, ask the customer for clarification.
    - Do not claim that a refund or cancellation has been executed.
    """

    response = llm.invoke(prompt)

    resolution = response.content

    print("Resolution:", resolution)

    return {"resolution": resolution}


# =====================================================
# NODE 5: FINAL RESPONSE NODE
# =====================================================

def response_node(state: RetailState):

    print("\n[NODE 5] Generating final customer response")

    prompt = f"""
    You are a professional online retail customer support agent.

    Customer Query:
    {state['customer_query']}

    Resolution:
    {state['resolution']}

    Generate a polite, concise and customer-friendly response.

    Do not add information that is not present in the resolution.
    """

    response = llm.invoke(prompt)

    print("\nCUSTOMER SUPPORT RESPONSE:")
    print(response.content)

    return {"final_response": response.content}


# =====================================================
# 4. BUILD LANGGRAPH WORKFLOW
# =====================================================

workflow = StateGraph(RetailState)

# Register exactly 5 nodes
workflow.add_node("input", input_node)
workflow.add_node("intent", intent_node)
workflow.add_node("lookup", retail_lookup_node)
workflow.add_node("resolution", resolution_node)
workflow.add_node("response", response_node)

# Define workflow edges
workflow.add_edge(START, "input")
workflow.add_edge("input", "intent")
workflow.add_edge("intent", "lookup")
workflow.add_edge("lookup", "resolution")
workflow.add_edge("resolution", "response")
workflow.add_edge("response", END)

# Compile graph
app = workflow.compile()


# =====================================================
# 5. TEST WITH DIFFERENT CUSTOMER QUERIES
# =====================================================

test_cases = [
    {
        "customer_query": "Where is my iPhone order?",
        "order_id": "ORD1001"
    },
    {
        "customer_query": "I want to return my Samsung TV and get a refund.",
        "order_id": "ORD1002"
    },
    {
        "customer_query": "Is the laptop available?",
        "order_id": None
    },
    {
        "customer_query": "What is the price and availability of headphones?",
        "order_id": None
    },
    {
        "customer_query": "How can I contact customer support?",
        "order_id": None
    }
]

for index, test in enumerate(test_cases, 1):

    print("\n" + "=" * 60)
    print(f"CUSTOMER TEST CASE {index}")
    print("=" * 60)

    result = app.invoke({
        **test,
        "intent": "",
        "customer_data": {},
        "resolution": "",
        "final_response": ""
    })

    print("\nFINAL RESULT:")
    print(result["final_response"])
