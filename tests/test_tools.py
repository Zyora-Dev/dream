import pytest

from dragon.tools import Registry, ToolError, collect, tool


@tool
def get_weather(city: str, units: str = "celsius") -> str:
    """Look up the current weather for a city."""
    return f"18 degrees {units} in {city}"


@tool
async def fetch_page(url: str) -> str:
    """Fetch a URL and return its text."""
    return f"contents of {url}"


def test_schema_is_generated_from_signature():
    t = get_weather.__dragon_tool__
    assert t.name == "get_weather"
    assert t.description == "Look up the current weather for a city."
    props = t.parameters["properties"]
    assert props["city"]["type"] == "string"
    assert t.parameters["required"] == ["city"]          # units has a default
    assert props["units"]["default"] == "celsius"


def test_extra_arguments_are_rejected():
    t = get_weather.__dragon_tool__
    assert t.parameters["additionalProperties"] is False


async def test_sync_tool_runs_in_a_thread():
    t = get_weather.__dragon_tool__
    assert await t.run({"city": "Chennai"}) == "18 degrees celsius in Chennai"


async def test_async_tool_is_awaited():
    t = fetch_page.__dragon_tool__
    assert t.is_async
    assert await t.run({"url": "x.com"}) == "contents of x.com"


async def test_bad_arguments_become_a_tool_error():
    t = get_weather.__dragon_tool__
    with pytest.raises(ToolError, match="Invalid arguments"):
        await t.run({"wrong_name": "Chennai"})


async def test_missing_required_argument_is_a_tool_error():
    t = get_weather.__dragon_tool__
    with pytest.raises(ToolError):
        await t.run({})


def test_registry_lookup_and_schemas():
    r = collect([get_weather, fetch_page])
    assert len(r) == 2
    assert "get_weather" in r
    assert r.get("get_weather").name == "get_weather"
    assert r.get("nope") is None
    assert {s["name"] for s in r.schemas()} == {"get_weather", "fetch_page"}


def test_duplicate_registration_is_rejected():
    r = Registry()
    r.add(get_weather.__dragon_tool__)
    with pytest.raises(ValueError, match="already registered"):
        r.add(get_weather.__dragon_tool__)


def test_undecorated_function_is_rejected():
    def plain(x: int) -> int:
        return x
    with pytest.raises(ValueError, match="not decorated"):
        collect([plain])
