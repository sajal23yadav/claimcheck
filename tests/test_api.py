from fastapi.testclient import TestClient

from claimcheck.service.api import create_app


def test_api_endpoints(built):
    client = TestClient(create_app(built))
    assert client.get("/healthz").json()["ok"] is True
    assert "<title>ClaimCheck" in client.get("/").text

    r = client.post("/verify", json={"claim": "curcumin reduces inflammation", "backend": "rules"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("SUPPORTED", "REFUTED", "NOT_ENOUGH_EVIDENCE")
    assert all("url" in e and e["url"].startswith("https://") for e in body["evidence"])

    s = client.post("/search", json={"query": "inflammation", "k": 3})
    assert s.status_code == 200 and len(s.json()["results"]) <= 3

    assert client.post("/verify", json={"claim": "x"}).status_code == 422  # too short
    assert "claimcheck_requests_total" in client.get("/metrics").text
