
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ticket_price_below_50():
    response = client.post(
        "/predict",
        json={
            "ticket_price_rs": 40,
            "days_since_release": 10,
            "star_rating": 4,
            "show_hour": 18,
            "screen_seats": 200,
            "distance_to_metro_km": 2,
            "language": "hindi",
            "location": "Mall"
        }
    )

    assert response.status_code == 422


def test_screen_seats_above_700():
    response = client.post(
        "/predict",
        json={
            "ticket_price_rs": 200,
            "days_since_release": 10,
            "star_rating": 4,
            "show_hour": 18,
            "screen_seats": 800,
            "distance_to_metro_km": 2,
            "language": "hindi",
            "location": "Mall"
        }
    )

    assert response.status_code == 422


def test_extra_field_rejected():
    response = client.post(
        "/predict",
        json={
            "ticket_price_rs": 200,
            "days_since_release": 10,
            "star_rating": 4,
            "show_hour": 18,
            "screen_seats": 200,
            "distance_to_metro_km": 2,
            "language": "hindi",
            "location": "Mall",
            "extra_field": "not allowed"
        }
    )

    assert response.status_code == 422
