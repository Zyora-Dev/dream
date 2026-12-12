import pytest

from dragon.taint import (
    Tainted,
    TaintError,
    escape,
    format_safe,
    guard,
    is_tainted,
    join_safe,
    sanitize,
    shell_verbs,
    sink,
    taint,
    trust,
)


def t(value="evil", **kw):
    return taint(value, source=kw.pop("source", "read_email"), **kw)


# -- taint-on-contact -----------------------------------------------------

def test_tainted_is_a_string():
    v = t("hello")
    assert v == "hello"
    assert isinstance(v, str)
    assert len(v) == 5


@pytest.mark.parametrize("operation", [
    lambda v: v.upper(),
    lambda v: v.lower().strip(),
    lambda v: v[0:2],
    lambda v: v + " more",
    lambda v: "echo " + v,
    lambda v: f"{v}",
    lambda v: f"{v:>20}",
    lambda v: "cmd %s" % v,
    lambda v: v.replace("a", "b"),
    lambda v: v * 2,
    lambda v: v.split()[0] if v.split() else v,
    lambda v: format_safe("echo {}", v),
    lambda v: join_safe(" ", ["echo", v]),
])
def test_taint_survives_operations(operation):
    assert is_tainted(operation(t("evil command")))


def test_multipart_fstrings_lose_taint_known_limitation():
    """BUILD_STRING concatenates at the C level, bypassing __add__.

    f"{v}" alone is tracked, but f"echo {v}" is not. Nothing a str subclass
    does can intercept the opcode. This is asserted so the limit is visible
    in the suite rather than discovered in production -- and it is why
    Agent(strict_sinks=...) exists.
    """
    v = t("evil")
    assert is_tainted(f"{v}")               # single interpolation: tracked
    assert not is_tainted(f"echo {v}")      # multi-part: lost
    assert not is_tainted(f"echo {v}")
    assert not is_tainted(" ".join(["echo", v]))


def test_clean_values_stay_clean():
    assert not is_tainted("safe")
    assert not is_tainted(format_safe("echo {}", "safe"))
    assert not is_tainted(join_safe(" ", ["a", "b"]))
    assert not is_tainted(42)


def test_containers_are_tainted_recursively():
    assert is_tainted(taint(["a", "b"], source="x"))
    assert is_tainted(taint({"k": "v"}, source="x"))
    assert is_tainted([1, 2, t()])
    assert is_tainted({"safe": "ok", "bad": t()})


def test_non_strings_cannot_carry_taint():
    # An int has no room for an injection; taint() leaves it alone.
    assert taint(42, source="x") == 42
    assert not is_tainted(taint(42, source="x"))


def test_encoding_to_bytes_is_refused():
    with pytest.raises(TaintError, match="without laundering"):
        t().encode()


def test_origins_accumulate_across_sources():
    a = taint("x", source="email")
    combined = a + taint("y", source="webpage")
    assert {o.source for o in combined.origins} == {"email", "webpage"}


# -- laundering -----------------------------------------------------------

def test_sanitize_clears_taint_and_strips_syntax():
    cleaned = sanitize(t("rm -rf /; echo $(whoami)"), "shell")
    assert not is_tainted(cleaned)
    for char in ";$()":
        assert char not in cleaned


def test_sanitize_sql_and_html():
    assert "'" not in sanitize(t("'; DROP TABLE users--"), "sql")
    assert escape(t("<script>")) == "&lt;script&gt;"
    assert not is_tainted(escape(t("<script>")))


def test_sanitize_rejects_unknown_kind():
    with pytest.raises(ValueError, match="Unknown sanitize kind"):
        sanitize(t(), "nonsense")


def test_trust_requires_a_reason():
    with pytest.raises(ValueError, match="requires a reason"):
        trust(t())
    assert not is_tainted(trust(t(), reason="checked against an allow-list"))


# -- guards and sinks -----------------------------------------------------

def test_guard_blocks_tainted_and_passes_clean():
    assert guard("safe", sink="shell") == "safe"
    with pytest.raises(TaintError):
        guard(t(), sink="shell")


def test_sink_decorator_blocks_tainted_arguments():
    @sink(name="shell")
    def run_shell(cmd: str) -> str:
        return f"ran {cmd}"

    assert run_shell("ls") == "ran ls"
    with pytest.raises(TaintError) as e:
        run_shell(t("rm -rf /"))
    assert e.value.parameter == "cmd"


def test_sink_can_watch_only_some_parameters():
    @sink(name="query", parameters=("params",))
    def execute(sql: str, params: str) -> str:
        return "ok"

    # sql is not watched, so a tainted template passes
    assert execute(t("SELECT 1"), "safe") == "ok"
    with pytest.raises(TaintError):
        execute("SELECT 1", t("evil"))


async def test_sink_works_on_async_functions():
    @sink(name="http")
    async def fetch(url: str) -> str:
        return "ok"

    assert await fetch("https://x.test") == "ok"
    with pytest.raises(TaintError):
        await fetch(t("https://evil.test"))


def test_laundered_value_passes_the_sink():
    @sink(name="shell")
    def run_shell(cmd: str) -> str:
        return f"ran {cmd}"

    assert run_shell(sanitize(t("ls -la"), "shell")).startswith("ran")
    assert run_shell(trust(t("ls"), reason="allow-listed")).startswith("ran")


# -- the error message is the documentation -------------------------------

def test_error_message_shows_provenance_and_remedies():
    value = taint("rm -rf /", source="read_email",
                  detail="from attacker@evil.com", step=3)
    with pytest.raises(TaintError) as e:
        guard(value, sink="shell", parameter="cmd")

    text = str(e.value)
    assert "rm -rf /" in text                   # what was blocked
    assert "read_email" in text                 # where it came from
    assert "attacker@evil.com" in text          # the detail
    assert "step 3" in text                     # when
    assert "sanitize(" in text                  # how to fix it
    assert "trust(" in text
    assert "docs:" in text                      # where to learn more


def test_error_message_truncates_huge_values():
    with pytest.raises(TaintError) as e:
        guard(t("A" * 5000), sink="shell")
    assert "..." in str(e.value)
    assert len(str(e.value)) < 1000


def test_error_exposes_structured_fields():
    with pytest.raises(TaintError) as e:
        guard(t(), sink="shell", parameter="cmd")
    assert e.value.sink == "shell"
    assert e.value.parameter == "cmd"
    assert e.value.origins[0].source == "read_email"


# -- found by an agent built with dragon ----------------------------------

def test_sets_are_tainted_recursively():
    """_origins_of recursed into sets; _apply_taint did not.

    Found by a code-review agent reading this file: taint({"a"}) returned
    an untainted set, so a tool returning a set of strings bypassed the
    whole mechanism.
    """
    tainted_set = taint({"a", "b"}, source="tool:x")
    assert is_tainted(tainted_set)
    assert all(isinstance(v, Tainted) for v in tainted_set)

    frozen = taint(frozenset({"a"}), source="tool:x")
    assert is_tainted(frozen)


def test_a_sink_called_directly_honours_its_allow_list():
    """The decorator ignored `allow` entirely.

    The agent loop reads the policy itself, so agents worked -- but calling
    your own sink directly blocked commands the allow-list permits. Found
    by the same review.
    """
    ran = []

    @sink(name="shell", allow=shell_verbs("ls", "pwd"))
    def run(cmd: str) -> str:
        ran.append(cmd)
        return "ok"

    untrusted = taint("ls -la", source="tool:read_email")
    assert run(untrusted) == "ok", "an allowed verb must pass"

    with pytest.raises(TaintError):
        run(taint("rm -rf /", source="tool:read_email"))

    with pytest.raises(TaintError):
        run(taint("ls && rm -rf /", source="tool:read_email"))

    assert ran == ["ls -la"]


def test_a_broken_allow_list_on_a_direct_call_fails_closed():
    @sink(name="shell", allow=lambda cmd: 1 / 0)
    def run(cmd: str) -> str:
        return "ran"

    with pytest.raises(TaintError):
        run(taint("pwd", source="tool:x"))


def test_format_safe_keeps_a_tainted_template():
    """Reported as a defect; it is not. Asserted so it stays true."""
    template = taint("echo {}", source="tool:email")
    assert is_tainted(format_safe(template, "safe"))


def test_join_safe_keeps_a_tainted_separator():
    """Also reported as a defect, also not. Pinned."""
    separator = taint(" && ", source="tool:email")
    assert is_tainted(join_safe(separator, ["ls", "pwd"]))
