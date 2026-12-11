"""Tests for the pure check logic of evals/ (not evals/ itself -- that needs the real gateway and doesn't run in
pytest -q, see evals/README.md). These are pure functions of RunResult objects, testable without a gateway -- they
deserve the same test-first discipline as the rest of the project.

Found live (first full smoke run of all four scenarios): the "which image fits best?" scenario was -- plausibly --
answered by the model as plain conversation (kind="conversation"), not as a job. The harness used to drop such replies
entirely (neither recorded nor checkable) and counted them automatically as "manual intervention needed", although a
correct conversation reply is a perfectly legitimate result."""
from evals.checks import (
    correct_item_chosen, correct_item_in_user_reply, file_id_referenced, finished_without_human_hint,
)
from evals.runtime import RunResult, StepRecord


def test_conversation_reply_no_longer_counts_as_intervention():
    result = RunResult(
        job_status_per_message=["conversation"],
        conversation_replies={0: "Ich würde das Klassenzimmer-Bild empfehlen."},
    )

    passed, detail = finished_without_human_hint(result)

    assert passed is True, detail


def test_real_stagnation_pause_stays_an_intervention():
    result = RunResult(job_status_per_message=["done"], intervention_needed=True)

    passed, _ = finished_without_human_hint(result)

    assert passed is False


def test_correct_item_chosen_finds_hit_in_conversation_reply():
    result = RunResult(conversation_replies={0: "Am besten passt auswahlbild_klassenzimmer.png dazu."})

    passed, detail = correct_item_chosen(
        result, message_index=0, file_id="irrelevant-for-this-path",
        filename_keyword="auswahlbild_klassenzimmer.png",
    )

    assert passed is True, detail


def test_correct_item_chosen_finds_hit_in_tool_arguments():
    # Falls back to the tool argument check when the model did make a job of it (e.g. image.analyze called with the
    # right file_id).
    result = RunResult(
        conversation_replies={},
        steps=[StepRecord(
            ordinal=0, tool="image.analyze", status="done",
            arguments={"file_id": "the-right-id", "question": "x"}, result=None, error=None,
        )],
    )

    passed, detail = correct_item_chosen(
        result, message_index=0, file_id="the-right-id", filename_keyword="klassenzimmer",
    )

    assert passed is True, detail


def test_correct_item_chosen_fails_when_neither():
    result = RunResult(conversation_replies={0: "Ich würde das Gebirgsbild empfehlen."})

    passed, detail = correct_item_chosen(
        result, message_index=0, file_id="the-right-id", filename_keyword="klassenzimmer",
    )

    assert passed is False, detail


def test_file_id_referenced_unchanged():
    result = RunResult(steps=[StepRecord(
        ordinal=0, tool="document.create_html", status="done",
        arguments={"images": [{"file_id": "the-right-id"}]}, result=None, error=None,
    )])

    passed, _ = file_id_referenced(result, "the-right-id")

    assert passed is True


def test_user_reply_check_reads_the_reply_not_the_reason():
    # The reason sentence ("I am analyzing ...") names no image; the reply the person sees does.
    result = RunResult(
        conversation_replies={0: "I am analyzing the provided images."},
        user_replies={0: "Das Bild **auswahlbild_klassenzimmer.png** passt am besten."},
    )
    keyword = "auswahlbild_klassenzimmer.png"
    assert correct_item_chosen(result, 0, "fid", keyword)[0] is False
    assert correct_item_in_user_reply(result, 0, "fid", keyword)[0] is True


def test_user_reply_check_fails_on_the_wrong_image():
    result = RunResult(user_replies={0: "Nimm auswahlbild_gebirge.png."})
    assert correct_item_in_user_reply(result, 0, "fid", "auswahlbild_klassenzimmer.png")[0] is False


def test_user_reply_check_falls_back_when_a_job_ran():
    # No conversation (the model made a job of it): judged by the tool arguments, as correct_item_chosen does.
    result = RunResult(steps=[StepRecord(0, "image.analyze", "done", {"file_id": "fid"}, None, None)])
    assert correct_item_in_user_reply(result, 0, "fid", "auswahlbild_klassenzimmer.png")[0] is True
