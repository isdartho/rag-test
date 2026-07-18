"""Unit tests for src/generator.py : build_prompt and generate_response.

* ``build_prompt`` assembles system + user messages and pulls context from
  ``retriever.query_documents`` (always called with ``n_results=3``).
* ``generate_response`` calls the live chat endpoint and returns the message
  content. We patch ``generator.client`` and ``retriever.query_documents`` so no
  network or vector-store call happens.
"""

from unittest import mock

from src import generator


def _chat_response(answer):
    """Build a fake OpenAI chat-completions response: ``choices[0].message.content``."""
    message = mock.MagicMock()
    message.content = answer
    choice = mock.MagicMock()
    choice.message = message
    response = mock.MagicMock()
    response.choices = [choice]
    return response


def test_build_prompt_returns_system_and_user_messages():
    with mock.patch("src.retriever.query_documents", return_value=["ctx A"]):
        messages = generator.build_prompt("What is it?")

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "What is it?"


def test_build_prompt_includes_retrieved_context_in_system_prompt():
    with mock.patch(
        "src.generator.query_documents", return_value=["Roman concrete used lime.", "It set underwater."]
    ):
        messages = generator.build_prompt("How did it set?")

    sys_content = messages[0]["content"]
    assert "Roman concrete used lime." in sys_content
    assert "It set underwater." in sys_content
    assert "How did it set?" not in sys_content  # question lives in the user turn


def test_build_prompt_joins_context_with_blank_lines():
    with mock.patch("src.generator.query_documents", return_value=["first", "second", "third"]):
        messages = generator.build_prompt("q")

    assert "\n\n".join(["first", "second", "third"]) in messages[0]["content"]


def test_build_prompt_queries_documents_with_n_results_three():
    with mock.patch("src.generator.query_documents", return_value=[]) as qd:
        generator.build_prompt("any question")

    qd.assert_called_once_with("any question", 3)


def test_generate_response_returns_answer_text():
    with mock.patch("src.retriever.query_documents", return_value=["ctx"]), mock.patch.object(
        generator.client.chat.completions, "create", return_value=_chat_response("It was lime.")
    ):
        answer = generator.generate_response("What was it?")

    assert answer == "It was lime."


def test_generate_response_calls_chat_with_configured_model():
    with mock.patch("src.retriever.query_documents", return_value=[]), mock.patch.object(
        generator.client.chat.completions, "create", return_value=_chat_response("ok")
    ) as create:
        generator.generate_response("q")

    _, kwargs = create.call_args
    assert kwargs["model"] == "gemini/gemma-4-31b-it"


def test_generate_response_uses_built_prompt_messages():
    captured = {}

    def fake_create(model, messages):
        captured["messages"] = messages
        return _chat_response("answer")

    with mock.patch("src.generator.query_documents", return_value=["c1"]), mock.patch.object(
        generator.client.chat.completions, "create", side_effect=fake_create
    ):
        generator.generate_response("tell me about rome")

    # The messages handed to the chat client must be exactly what build_prompt made.
    assert captured["messages"][1]["content"] == "tell me about rome"
    assert captured["messages"][0]["role"] == "system"
