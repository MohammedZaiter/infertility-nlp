import sys
import types

import pytest

from infertility_nlp.task1_comments import scrape

ITEM = {"cid": "c1", "videoWebUrl": "https://www.tiktok.com/@x/video/11", "text": "good luck", "diggCount": 2, "uniqueId": "u"}


@pytest.mark.parametrize("run", [{"defaultDatasetId": "d1"}, types.SimpleNamespace(default_dataset_id="d1")])
def test_works_with_old_and_new_apify_client_and_bills_once(tmp_path, monkeypatch, run):
    calls = []

    class Client:
        def __init__(self, token): ...
        def actor(self, name): return types.SimpleNamespace(call=lambda run_input: calls.append(run_input) or run)
        def dataset(self, key):
            assert key == "d1"
            return types.SimpleNamespace(iterate_items=lambda: iter([ITEM]))

    monkeypatch.setitem(sys.modules, "apify_client", types.SimpleNamespace(ApifyClient=Client))
    monkeypatch.setenv("APIFY_TOKEN", "test")
    out = scrape.collect_comments(["11"], tmp_path / "comments.csv", "actor", 20, 0)
    assert len(calls) == 1 and calls[0]["commentsPerPost"] == 20
    assert out.loc[0, "post_id"] == "11" and out.loc[0, "text"] == "good luck"
