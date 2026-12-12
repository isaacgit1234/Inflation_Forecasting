import pandas as pd
import pytest

from inflcast import fred


class FakeResp:
    def __init__(self, status=200, json_data=None, text=""):
        self.status_code = status
        self._json = json_data
        self.text = text

    def json(self):
        return self._json


class FakeSession:
    def __init__(self, resp):
        self.resp = resp
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.resp


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(fred.time, "sleep", lambda *_: None)


def test_json_route_parses_and_drops_missing():
    payload = {"observations": [
        {"date": "2024-01-01", "value": "300.1"},
        {"date": "2024-02-01", "value": "."},
        {"date": "2024-03-01", "value": "301.5"},
    ]}
    sess = FakeSession(FakeResp(json_data=payload))
    s = fred.fetch_series("CPIAUCSL", api_key="k", session=sess)
    assert list(s.values) == [300.1, 301.5]
    assert sess.calls[0][0] == fred.API_URL and sess.calls[0][1]["api_key"] == "k"


def test_csv_route_used_without_key():
    text = "observation_date,T10YIE\n2024-01-02,2.25\n2024-01-03,.\n2024-01-04,2.30\n"
    sess = FakeSession(FakeResp(text=text))
    s = fred.fetch_series("T10YIE", api_key=None, session=sess)
    assert list(s.values) == [2.25, 2.30]
    assert sess.calls[0][0] == fred.CSV_URL


def test_http_error_not_retried_for_403():
    sess = FakeSession(FakeResp(status=403))
    with pytest.raises(fred.FredError):
        fred.fetch_series("CPIAUCSL", api_key="bad", session=sess)
    assert len(sess.calls) == 1


def test_cache_written_then_used_when_network_fails(tmp_path):
    payload = {"observations": [{"date": "2024-01-01", "value": "300.1"}]}
    ok = FakeSession(FakeResp(json_data=payload))
    first = fred.get_series("cpi", api_key="k", cache_dir=tmp_path, session=ok)

    down = FakeSession(FakeResp(status=500))
    with pytest.warns(UserWarning, match="cached copy"):
        second = fred.get_series("cpi", api_key="k", cache_dir=tmp_path, session=down)
    pd.testing.assert_series_equal(first, second, check_names=False, check_freq=False)


def test_no_cache_and_no_network_raises(tmp_path):
    with pytest.raises(fred.FredError):
        fred.get_series("cpi", api_key="k", cache_dir=tmp_path, session=FakeSession(FakeResp(status=500)))
