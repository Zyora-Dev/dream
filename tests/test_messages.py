from dragon.messages import (
    Conversation,
    Message,
    ToolCall,
    ToolResult,
    assistant,
    system,
    tool,
    user,
)


def test_roles_and_helpers():
    assert system("s").role == "system"
    assert user("u").role == "user"
    assert assistant("a").role == "assistant"


def test_wants_tools():
    call = ToolCall(id="1", name="get_weather", arguments={"city": "Chennai"})
    assert assistant(tool_calls=(call,)).wants_tools
    assert not assistant("just text").wants_tools


def test_goal_is_pinned_to_first_user_message():
    c = Conversation()
    c.append(system("You are helpful."))
    c.append(user("Find the weather"))
    c.append(user("Actually, also the time"))
    assert c.goal == "Find the weather"


def test_system_message_does_not_become_the_goal():
    c = Conversation()
    c.append(system("You are helpful."))
    assert c.goal is None


def test_conversation_sequence():
    c = Conversation()
    c.append(user("hi"))
    c.append(assistant("hello"))
    assert len(c) == 2
    assert c.last.content == "hello"
    assert [m.role for m in c] == ["user", "assistant"]


def test_tool_result_carries_failure_without_raising():
    r = ToolResult(call_id="1", name="x", content="boom", ok=False)
    m = tool((r,))
    assert m.role == "tool"
    assert m.tool_results[0].ok is False


def test_messages_are_immutable():
    import dataclasses

    import pytest
    m = Message(role="user", content="hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.content = "changed"
