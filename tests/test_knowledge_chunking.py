from assistant.knowledge import chunking
from assistant.knowledge.chunking import chunk
from assistant.knowledge.extraction import Segment


def _segment(word_count: int, location: dict, prefix: str = "word") -> Segment:
    text = " ".join(f"{prefix}{i}" for i in range(word_count))
    return Segment(text=text, location=location)


def test_chunk_empty_list_returns_empty_list():
    assert chunk([]) == []


def test_target_words_default_is_small_enough_for_embedding_batch_size():
    # Found live: real PDF running-text chunks with the old default (800 words) sometimes had >1500 tokens -- the
    # gateway refused them with "input (1531 tokens) is too large to process (current batch size: 512)". 800 words
    # of running text were ~1.94 tokens/word there; the default must stay below that with a decent safety margin.
    assert chunking.TARGET_WORDS <= 260


def test_chunk_one_small_segment_stays_one_chunk():
    segments = [_segment(50, {"page": 1})]

    chunks = chunk(segments, target_words=800)

    assert len(chunks) == 1
    assert chunks[0].location == {"page": 1}


def test_chunk_combines_small_segments_up_to_the_target():
    segments = [_segment(100, {"page": i}) for i in range(1, 4)]

    chunks = chunk(segments, target_words=800)

    assert len(chunks) == 1
    assert chunks[0].location == {"page": 1}


def test_chunk_splits_when_the_target_is_exceeded():
    segments = [_segment(300, {"page": i}) for i in range(1, 5)]  # 4 x 300 = 1200 words

    chunks = chunk(segments, target_words=800, overlap=0.0)

    assert len(chunks) == 2
    assert chunks[0].location == {"page": 1}
    assert chunks[1].location == {"page": 3}


def test_chunk_never_cuts_a_segment():
    segments = [_segment(300, {"page": i}, prefix=f"s{i}_w") for i in range(1, 5)]

    chunks = chunk(segments, target_words=800, overlap=0.0)

    # every segment appears completely in exactly one chunk
    for i in range(1, 5):
        marker = f"s{i}_w0"
        occurrences = [c for c in chunks if marker in c.text]
        assert len(occurrences) == 1


def test_chunk_oversized_segment_forms_its_own_chunk():
    segments = [_segment(50, {"page": 1}), _segment(2000, {"page": 2}), _segment(50, {"page": 3})]

    chunks = chunk(segments, target_words=800, overlap=0.0)

    big_segment_chunks = [c for c in chunks if "word0" in c.text and c.location == {"page": 2}]
    assert len(big_segment_chunks) == 1
    assert len(big_segment_chunks[0].text.split()) == 2000


def test_chunk_without_max_words_hard_does_not_split():
    # Default behaviour unchanged: without max_words_hard nothing is ever split hard, however big a segment is --
    # only a caller that explicitly asks for the safety limit (see index.py) gets it.
    segments = [_segment(1000, {"page": 1})]

    chunks = chunk(segments, target_words=200, overlap=0.0)

    assert len(chunks) == 1
    assert len(chunks[0].text.split()) == 1000


def test_chunk_splits_extremely_oversized_segment_hard_when_asked():
    # Found live: some PDF pages are on their own already much larger than any sensible target size (>2500 tokens
    # observed), and the tokens-per-word ratio varies enough that even medium-sized chunks can exceed the embedding
    # server's hard input limit. "Never cut in the middle of a segment" must not prevent that -- with max_words_hard
    # the text is split at word boundaries when necessary.
    segments = [_segment(1000, {"page": 1})]

    chunks = chunk(segments, target_words=200, overlap=0.0, max_words_hard=100)

    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 100
        assert c.location == {"page": 1}
    # no word is lost or duplicated
    total_words = sum(len(c.text.split()) for c in chunks)
    assert total_words == 1000


def test_chunk_repeats_last_segment_as_overlap():
    segments = [_segment(300, {"page": i}, prefix=f"s{i}_w") for i in range(1, 5)]

    chunks = chunk(segments, target_words=800, overlap=0.3)

    assert len(chunks) >= 2
    # the last segment of chunk 1 must also appear at the start of chunk 2
    last_segment_marker = "s2_w0"
    assert last_segment_marker in chunks[0].text
    assert last_segment_marker in chunks[1].text
