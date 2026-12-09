from preciocentral.adapters.explainers import describe_feature_es, drivers_text_es


def test_simple_feature_in_plain_spanish():
    assert describe_feature_es("ret_1", 0.02) == "el precio subió 2% la semana pasada"
    assert describe_feature_es("ret_1", -0.15) == "el precio bajó 15% la semana pasada"


def test_weather_feature_in_spanish():
    t = describe_feature_es("rain_oriente_anom_lag4", 30.0)
    assert "lluvia" in t and "Oriente antioqueño" in t and "4 semanas" in t


def test_unknown_feature_falls_back_to_name():
    assert describe_feature_es("weird_thing", 1) == "weird_thing"


def test_drivers_text_says_push_direction():
    t = drivers_text_es([("ret_1", 0.01, 0.02), ("tgt_december", -0.01, 1)])
    assert "empuja el precio hacia arriba" in t
    assert "empuja el precio hacia abajo" in t
