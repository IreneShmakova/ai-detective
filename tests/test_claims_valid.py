from src.validate_claims import validate


def test_dataset_is_valid():
    errors = validate("data")
    assert errors == [], f"Ошибки в досье: {errors}"