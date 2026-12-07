import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app as app_module  # noqa: E402

EXPECTED_FIELDS = [
    "ph",
    "iron",
    "nitrate",
    "chloride",
    "lead",
    "zinc",
    "color",
    "turbidity",
    "fluoride",
    "copper",
    "odor",
    "sulphate",
    "conductivity",
    "chlorine",
    "manganese",
    "total_dissolved_solids",
    "source",
    "water_temperature",
    "air_temperature",
    "month",
    "date",
    "time_of_the_day",
]

SAMPLE_PAYLOAD = {
    "ph": "7.2",
    "iron": "0.05",
    "nitrate": "4.5",
    "chloride": "120.0",
    "lead": "0.001",
    "zinc": "1.1",
    "color": "Colorless",
    "turbidity": "0.4",
    "fluoride": "0.7",
    "copper": "0.2",
    "odor": "1.0",
    "sulphate": "95.0",
    "conductivity": "320.0",
    "chlorine": "2.0",
    "manganese": "0.02",
    "total_dissolved_solids": "240.0",
    "source": "River",
    "water_temperature": "19.0",
    "air_temperature": "25.0",
    "month": "May",
    "date": "15",
    "time_of_the_day": "10",
}


@pytest.fixture()
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def test_category_mappings():
    assert len(app_module.month_dict) == 12
    assert len(app_module.color_of_water) == 5
    assert len(app_module.water_body) == 8
    assert app_module.color_of_water["Colorless"] == 0
    assert app_module.water_body["River"] == 4
    assert app_module.month_dict["May"] == 8


def test_index_page_renders_all_inputs(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    for field in EXPECTED_FIELDS:
        assert f'name="{field}"' in html


@pytest.mark.parametrize("label", ["drinkable water", "not drinkable"])
def test_predict_form_success(client, monkeypatch, label):
    captured = {}

    def fake_predict(dataset):
        captured["shape"] = dataset.shape
        captured["values"] = dataset[0].tolist()
        return label

    monkeypatch.setattr(app_module, "predict", fake_predict)

    response = client.post("/predict", data=SAMPLE_PAYLOAD)
    assert response.status_code == 200
    assert label in response.get_data(as_text=True)
    assert captured["shape"] == (1, 22)
    # Verify exact feature ordering: color (index 6) precedes turbidity (index 7)
    assert captured["values"][0] == pytest.approx(7.2)
    assert captured["values"][6] == app_module.color_of_water["Colorless"]
    assert captured["values"][7] == pytest.approx(0.4)
    assert captured["values"][16] == app_module.water_body["River"]
    assert captured["values"][19] == app_module.month_dict["May"]


def test_predict_missing_field_returns_400(client):
    incomplete = dict(SAMPLE_PAYLOAD)
    incomplete.pop("ph")
    response = client.post("/predict", data=incomplete)
    assert response.status_code == 400


def test_predict_non_numeric_input_fails(client):
    bad_payload = dict(SAMPLE_PAYLOAD)
    bad_payload["ph"] = "not-a-number"
    response = client.post("/predict", data=bad_payload)
    assert response.status_code in (400, 500)
