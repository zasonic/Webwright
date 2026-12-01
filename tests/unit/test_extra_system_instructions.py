from webwright.agents.default import AgentConfig, DefaultAgent
from webwright.config import get_config_from_spec
from webwright.utils.serialize import recursive_merge


class _StopRun(Exception):
    pass


class _RecordingModel:
    def format_message(self, *, role: str, content, extra=None) -> dict:
        return {"role": role, "content": content, "extra": extra or {}}

    def get_template_vars(self) -> dict:
        return {}

    def serialize(self) -> dict:
        return {}

    def query(self, messages):
        raise _StopRun  # halt run() right after the seed messages are built


class _NullEnv:
    def get_template_vars(self) -> dict:
        return {}

    def serialize(self) -> dict:
        return {}

    def prepare(self, **kwargs) -> None:  # pragma: no cover
        pass

    def execute(self, action):  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover
        pass


def _agent(**config_overrides) -> DefaultAgent:
    config = {
        "system_template": "base system prompt",
        "instance_template": "Task: {{ task }}",
        "step_limit": 1,
        "debug_log": False,
        **config_overrides,
    }
    return DefaultAgent(_RecordingModel(), _NullEnv(), **config)


def test_extra_system_instructions_default_empty() -> None:
    assert AgentConfig(system_template="s", instance_template="i").extra_system_instructions == ""


def test_extra_system_instructions_appended_to_system_message() -> None:
    agent = _agent(extra_system_instructions="## Finance CLIs\nuse curl")

    try:
        agent.run("t")
    except _StopRun:
        pass

    system_message = agent.messages[0]
    assert system_message["role"] == "system"
    assert system_message["content"] == "base system prompt\n\n## Finance CLIs\nuse curl"


def test_system_message_unchanged_without_extra_instructions() -> None:
    agent = _agent()

    try:
        agent.run("t")
    except _StopRun:
        pass

    assert agent.messages[0]["content"] == "base system prompt"


def test_finance_tools_overlay_merges_onto_base() -> None:
    config = recursive_merge(
        get_config_from_spec("base.yaml"),
        get_config_from_spec("finance_tools.yaml"),
    )

    extra = config["agent"]["extra_system_instructions"]
    assert "tradingagents analyze" in extra
    assert "/api/v1/equity/price/historical" in extra
    # The base system template must be untouched by the overlay.
    assert "web agent operating through a local terminal" in config["agent"]["system_template"]
