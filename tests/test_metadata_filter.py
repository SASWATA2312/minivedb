from minivedb import MetadataFilter


def test_metadata_filter():
    records = [
        {"id": "v1", "metadata": {"subject": "OS", "topic": "paging"}},
        {"id": "v2", "metadata": {"subject": "OS", "topic": "memory"}},
        {"id": "v3", "metadata": {"subject": "CN", "topic": "routing"}},
    ]
    assert MetadataFilter.filter_records(records, {"subject": "OS"}) == records[:2]
    assert MetadataFilter.filter_records(records, {"subject": "OS", "topic": "paging"}) == records[:1]

