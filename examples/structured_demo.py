"""Typed results from a real model.

    set -a && source .env && set +a
    python examples/structured_demo.py sarvam
"""

import asyncio
import os
import sys

from pydantic import BaseModel, Field

from dragon import Agent, fireworks, sarvam, tool


class LineItem(BaseModel):
    description: str
    quantity: int
    unit_price: float


class Invoice(BaseModel):
    invoice_number: str
    vendor: str
    items: list[LineItem]
    total: float
    currency: str = Field(description="ISO 4217 code, e.g. INR")


EMAIL = """
From: accounts@suppliesco.in
Subject: Invoice SC-2291

Hi,

Please find the details for invoice SC-2291 below.

  2 x A4 paper reams   @ 340.00 each
  1 x toner cartridge  @ 4,250.00
  5 x pens (box)       @ 120.00 each

Total due: 5,530.00 INR
Payment within 30 days.

SuppliesCo
"""


@tool
def read_email(message_id: str) -> str:
    """Read an email from the inbox."""
    return EMAIL


async def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "sarvam"

    if which == "sarvam":
        if not os.environ.get("SARVAM_API_KEY"):
            sys.exit("SARVAM_API_KEY is not set")
        # Sarvam's docs: with reasoning on, structured JSON can land in the
        # reasoning trace and leave content empty.
        model = sarvam(
            os.environ.get("SARVAM_MODEL", "sarvam-105b"),
            extra_body={"reasoning_effort": "none"},
        )
    else:
        if not os.environ.get("FIREWORKS_API_KEY"):
            sys.exit("FIREWORKS_API_KEY is not set")
        model = fireworks(os.environ.get(
            "FIREWORKS_MODEL", "accounts/fireworks/models/kimi-k2-instruct-0905"))

    agent = Agent(model=model, tools=[read_email])

    print(f"--- {which}: {model.model} ---\n")
    run = await agent.run(
        "Read email SC-2291 and extract the invoice.", output=Invoice
    )

    invoice = run.value
    print(f"type: {type(invoice).__name__}")
    print(f"number:   {invoice.invoice_number}")
    print(f"vendor:   {invoice.vendor}")
    print(f"currency: {invoice.currency}")
    print("items:")
    for item in invoice.items:
        print(f"  {item.quantity} x {item.description} @ {item.unit_price}")
    print(f"total:    {invoice.total}")

    computed = sum(i.quantity * i.unit_price for i in invoice.items)
    consistent = abs(computed - invoice.total) < 0.01
    print(f"\nline items sum to {computed}, stated total {invoice.total}: "
          f"{'consistent' if consistent else 'INCONSISTENT'}")

    # Internal consistency is not accuracy. A model that invents an invoice
    # invents a matching total too, so the sum check passes on fiction. The
    # only real test is whether the values appear in the source.
    print("\ngrounding -- do these values appear in the email?")
    checks = {
        "invoice number": invoice.invoice_number in EMAIL,
        "vendor": any(w in EMAIL for w in invoice.vendor.split() if len(w) > 3),
        "currency": invoice.currency in EMAIL,
        "total": (f"{invoice.total:,.2f}" in EMAIL
                  or f"{invoice.total:.2f}" in EMAIL),
    }
    for field, found in checks.items():
        print(f"  {field:<16} {'found' if found else 'NOT IN SOURCE -- fabricated'}")

    if not all(checks.values()):
        print("\n  The schema validated, but the content is invented.")
        print("  Structured output guarantees shape, never truth.")

    repairs = [s for s in run.steps if s.error]
    print(f"\nrepair rounds needed: {len(repairs)}")

    await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
