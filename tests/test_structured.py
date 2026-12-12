import json

import httpx
import pytest
from pydantic import BaseModel, Field

from dragon.adapters import OpenAICompatible
from dragon.agent import Agent
from dragon.messages import assistant, user
from dragon.structured import OutputError, OutputSpec, _extract_json, _tighten
from dragon.tools import tool


class Item(BaseModel):
    name: str
    quantity: int


class Order(BaseModel):
    items: list[Item]
    city: str


class Invoice(BaseModel):
    number: str
    total: float
    paid: bool = False


# -- schema generation ----------------------------------------------------

def test_strict_mode_requirements_are_added():
    """Pydantic omits what strict providers insist on."""
    schema = OutputSpec(model=Order).json_schema()
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["items", "city"]
    # Nested models too, or the provider rejects the whole schema.
    assert schema["$defs"]["Item"]["additionalProperties"] is False
    assert schema["$defs"]["Item"]["required"] == ["name", "quantity"]


def test_fields_with_defaults_are_still_required_under_strict():
    """Strict mode has no notion of optional, so `paid` must be listed."""
    schema = OutputSpec(model=Invoice).json_schema()
    assert set(schema["required"]) == {"number", "total", "paid"}


def test_schema_name_is_sanitised_for_providers():
    class Weird_Name(BaseModel):
        x: int

    assert OutputSpec(model=Weird_Name).name == "Weird_Name"


def test_response_format_matches_the_documented_shape():
    body = OutputSpec(model=Order).response_format()
    assert body["type"] == "json_schema"
    assert body["json_schema"]["name"] == "Order"
    assert body["json_schema"]["strict"] is True
    assert "schema" in body["json_schema"]


def test_arrays_of_objects_are_tightened():
    schema = _tighten({
        "type": "object",
        "properties": {"rows": {"type": "array",
                                "items": {"type": "object",
                                          "properties": {"a": {"type": "string"}}}}},
    })
    assert schema["properties"]["rows"]["items"]["additionalProperties"] is False


# -- parsing --------------------------------------------------------------

def test_clean_json_parses():
    value = OutputSpec(model=Invoice).parse('{"number":"INV-1","total":99.5,"paid":true}')
    assert value.number == "INV-1"
    assert value.total == 99.5


@pytest.mark.parametrize("reply", [
    '{"number":"INV-1","total":10,"paid":false}',
    '```json\n{"number":"INV-1","total":10,"paid":false}\n```',
    '```\n{"number":"INV-1","total":10,"paid":false}\n```',
    'Here is the invoice:\n{"number":"INV-1","total":10,"paid":false}\nLet me know!',
])
def test_json_is_found_however_the_model_wraps_it(reply):
    value = OutputSpec(model=Invoice).parse(reply)
    assert value.number == "INV-1"


def test_a_reply_with_no_json_names_the_reasoning_trap():
    """Sarvam puts the JSON in the reasoning trace when thinking is on."""
    with pytest.raises(OutputError) as e:
        OutputSpec(model=Invoice).parse("I could not find that invoice.")
    assert "no JSON" in str(e.value)
    assert "reasoning_effort" in str(e.value)      # the actual cause


def test_validation_errors_name_the_field():
    with pytest.raises(OutputError) as e:
        OutputSpec(model=Invoice).parse('{"number":"INV-1","total":"free"}')
    message = str(e.value)
    assert "total" in message
    assert "received" in message       # shows what actually arrived


def test_nested_validation_errors_give_a_path():
    with pytest.raises(OutputError) as e:
        OutputSpec(model=Order).parse('{"items":[{"name":"x","quantity":"two"}],"city":"C"}')
    assert "items.0.quantity" in str(e.value)


def test_extract_json_handles_arrays_and_rejects_scalars():
    assert _extract_json('[1, 2]') == [1, 2]
    assert _extract_json('42') is None          # a scalar is not a result
    assert _extract_json('') is None


# -- the adapter ----------------------------------------------------------

async def test_response_format_is_sent_when_supported():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {
            "content": '{"number":"INV-1","total":10,"paid":false}'}}]})

    a = OpenAICompatible(model="m", base_url="https://x.test/v1")
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await a.generate([user("hi")], [], OutputSpec(model=Invoice))

    assert seen["response_format"]["json_schema"]["name"] == "Invoice"


async def test_response_format_is_omitted_when_unsupported():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    a = OpenAICompatible(model="m", base_url="https://x.test/v1",
                         native_structured_output=False)
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await a.generate([user("hi")], [], OutputSpec(model=Invoice))

    assert "response_format" not in seen


# -- the agent loop -------------------------------------------------------

class FakeModel:
    native_structured_output = True

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def generate(self, messages, tools, output=None):
        self.calls.append(output)
        return self.replies.pop(0)

    async def aclose(self):
        pass


async def test_run_returns_a_typed_value():
    model = FakeModel([assistant('{"number":"INV-7","total":42.0,"paid":true}')])
    run = await Agent(model=model).run("extract it", output=Invoice)

    assert isinstance(run.value, Invoice)
    assert run.value.total == 42.0
    assert run.value.paid is True
    assert model.calls[0].model is Invoice      # spec reached the adapter


async def test_value_is_none_when_no_output_requested():
    run = await Agent(model=FakeModel([assistant("plain text")])).run("hi")
    assert run.value is None
    assert run.output == "plain text"


async def test_the_model_is_asked_to_repair_bad_output():
    model = FakeModel([
        assistant('{"number":"INV-7","total":"free"}'),     # wrong type
        assistant('{"number":"INV-7","total":0.0,"paid":false}'),
    ])
    run = await Agent(model=model).run("extract", output=Invoice)

    assert run.value.total == 0.0
    # The failure was recorded, not hidden.
    assert any(s.error and "total" in s.error for s in run.steps)


async def test_repair_gives_up_after_the_configured_retries():
    model = FakeModel([assistant("not json")] * 5)
    with pytest.raises(OutputError, match="after 2 attempts"):
        await Agent(model=model, output_retries=1).run("extract", output=Invoice)


async def test_tools_and_structured_output_work_together():
    @tool
    def lookup(number: str) -> str:
        """Look up an invoice."""
        return "INV-7, 42.00, unpaid"

    from dragon.messages import ToolCall

    model = FakeModel([
        assistant(tool_calls=(ToolCall(id="1", name="lookup",
                                       arguments={"number": "INV-7"}),)),
        assistant("I found invoice INV-7 for 42.00, unpaid."),
        assistant('{"number":"INV-7","total":42.0,"paid":false}'),
    ])
    run = await Agent(model=model, tools=[lookup]).run("find INV-7", output=Invoice)

    assert run.value.number == "INV-7"
    assert len(run.tool_calls) == 1


async def test_the_schema_is_withheld_until_tools_have_run():
    """Constraining the first call makes the model invent an answer.

    Live against sarvam-105b, sending response_format on the opening call
    produced a well-formed invoice for "Acme Corp" from an email naming
    SuppliesCo -- the model filled the schema instead of reading anything.
    So the schema is requested only after the model stops calling tools.
    """
    @tool
    def lookup(number: str) -> str:
        """Look up an invoice."""
        return "INV-7, 42.00, unpaid"

    from dragon.messages import ToolCall

    model = FakeModel([
        assistant(tool_calls=(ToolCall(id="1", name="lookup",
                                       arguments={"number": "INV-7"}),)),
        assistant("Found it: INV-7, 42.00, unpaid."),
        assistant('{"number":"INV-7","total":42.0,"paid":false}'),
    ])
    await Agent(model=model, tools=[lookup]).run("find INV-7", output=Invoice)

    # calls[i] is the OutputSpec passed on request i.
    assert model.calls[0] is None, "first call must not constrain output"
    assert model.calls[1] is None, "still gathering -- no schema yet"
    assert model.calls[2] is not None, "schema requested once gathering ended"


async def test_without_tools_the_schema_goes_on_the_first_call():
    """Nothing to gather, so there is no reason to wait."""
    model = FakeModel([assistant('{"number":"X","total":1.0,"paid":false}')])
    await Agent(model=model).run("extract", output=Invoice)
    assert model.calls[0] is not None


async def test_prompt_fallback_is_used_without_native_support():
    class NoNative(FakeModel):
        native_structured_output = False

    model = NoNative([assistant('{"number":"INV-1","total":1.0,"paid":false}')])
    run = await Agent(model=model).run("extract", output=Invoice)

    assert run.value.number == "INV-1"
    # The schema was put in the conversation instead.
    assert any("schema" in m.content for m in run.conversation.messages
               if m.role == "system")
