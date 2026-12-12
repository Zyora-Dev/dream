"""Isolate why a model fabricates values under structured output.

Four cases: reasoning on/off, crossed with plain text and structured
output. Each prints what the model extracted from an email it was given.

This found a real bug. The original results were:

    A) plain text, reasoning ON    -> SuppliesCo, 5,530.00 INR   correct
    B) plain text, reasoning NONE  -> SuppliesCo, 5,530.00 INR   correct
    C) structured, reasoning NONE  -> Some Company, 100.0 USD    invented
    D) structured, reasoning ON    -> Acme Corp, 1500.0 USD      invented

Reasoning was not the variable; response_format was. dragon had been
sending the JSON schema on the opening call, before any tool had run, and
a model constrained to a schema with no facts available fills it in rather
than asking for data. The schema is now withheld until the model stops
calling tools.

Keep this file. The bug was invisible to unit tests -- every mock passed,
because a mock returns whatever tool call it was scripted to return.

    set -a && source .env && set +a
    python examples/diagnose_structured.py
"""
import asyncio, os, sys
from pydantic import BaseModel
from dragon import Agent, sarvam, tool

EMAIL = """
From: accounts@suppliesco.in
Subject: Invoice SC-2291

  2 x A4 paper reams   @ 340.00 each
  1 x toner cartridge  @ 4,250.00
  5 x pens (box)       @ 120.00 each

Total due: 5,530.00 INR
"""

class LineItem(BaseModel):
    description: str
    quantity: int
    unit_price: float

class Invoice(BaseModel):
    invoice_number: str
    vendor: str
    items: list[LineItem]
    total: float
    currency: str

@tool
def read_email(message_id: str) -> str:
    """Read an email from the inbox."""
    return EMAIL

async def main():
    key = os.environ["SARVAM_API_KEY"]

    print("A) plain text, reasoning ON (default)")
    m = sarvam("sarvam-105b", api_key=key)
    agent = Agent(model=m, tools=[read_email])
    run = await agent.run("Read email SC-2291 and tell me the vendor and total.")
    print("  ", run.output[:200].replace("\n", " "))
    await m.aclose()

    print("\nB) plain text, reasoning NONE")
    m = sarvam("sarvam-105b", api_key=key, extra_body={"reasoning_effort": "none"})
    agent = Agent(model=m, tools=[read_email])
    run = await agent.run("Read email SC-2291 and tell me the vendor and total.")
    print("  ", run.output[:200].replace("\n", " "))
    await m.aclose()

    print("\nC) structured, reasoning NONE")
    m = sarvam("sarvam-105b", api_key=key, extra_body={"reasoning_effort": "none"})
    agent = Agent(model=m, tools=[read_email])
    run = await agent.run("Read email SC-2291 and extract the invoice.", output=Invoice)
    print("  ", run.value.vendor, run.value.total, run.value.currency)
    await m.aclose()

    print("\nD) structured, reasoning ON (the trap Sarvam warns about)")
    m = sarvam("sarvam-105b", api_key=key)
    agent = Agent(model=m, tools=[read_email])
    try:
        run = await agent.run("Read email SC-2291 and extract the invoice.", output=Invoice)
        print("  ", run.value.vendor, run.value.total, run.value.currency)
    except Exception as e:
        print("   FAILED:", str(e)[:200].replace("\n", " "))
    await m.aclose()

asyncio.run(main())
