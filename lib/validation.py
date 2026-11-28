from lib.response_formatter import format_error_response

MIN_QUESTION_LENGTH = 3


def validate_question_payload(payload):
    """Validate the JSON body for POST /api/ask.

    Return:
        (question, None) when valid
        (None, error_dict) when invalid
    """
    if not isinstance(payload, dict):
        return None, format_error_response(
            "invalid_request",
            "Request body must be a JSON object.",
        )

    if "question" not in payload:
        return None, format_error_response(
            "missing_question",
            "Request body must include a question field.",
        )

    question = payload["question"]
    if not isinstance(question, str):
        return None, format_error_response(
            "invalid_question",
            "Question must be a string.",
        )

    cleaned = question.strip()
    if not cleaned:
        return None, format_error_response(
            "empty_question",
            "Question cannot be blank.",
        )

    if len(cleaned) < MIN_QUESTION_LENGTH:
        return None, format_error_response(
            "short_question",
            f"Question must be at least {MIN_QUESTION_LENGTH} characters.",
        )

    return cleaned, None
