from assistant.web.routes import _location_text


def test_location_text_page():
    assert _location_text({"page": 7}) == "Page 7"


def test_location_text_paragraph():
    assert _location_text({"paragraph": 3}) == "Paragraph 3"


def test_location_text_slide():
    # Wasn't covered before -- fell back to the generic ", ".join form ("slide: 3") instead of showing "Slide 3".
    assert _location_text({"slide": 3}) == "Slide 3"


def test_location_text_chapter():
    assert _location_text({"chapter": 2}) == "Chapter 2"


def test_location_text_unknown_key_falls_back_generically():
    assert _location_text({"something": 1}) == "something: 1"


def test_location_text_transcript():
    assert _location_text({"transcript": True}) == "Transcript"
