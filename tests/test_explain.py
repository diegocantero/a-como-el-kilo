from preciocentral.adapters.explainers import TemplateExplainer, describe_feature, top_drivers

import pandas as pd


def test_top_drivers_ranks_by_absolute_shap_and_skips_bias():
    shap = pd.DataFrame({"feature": ["__bias__", "ret_1", "rain_oriente_lag2", "tgt_december", "product_code"],
                         "shap": [0.5, -0.03, 0.08, 0.01, 0.2],
                         "value": [None, -0.1, 120.0, 1.0, None]})
    d = top_drivers(shap, k=2)
    assert [f for f, _, _ in d] == ["rain_oriente_lag2", "ret_1"]


def test_template_text_matches_drivers_and_numbers():
    drivers = [("rain_oriente_lag2", 0.08, 120.0), ("ret_1", -0.03, -0.1)]
    text = TemplateExplainer().explain("Papa capira", 0.08, (0.03, 0.13), drivers)
    assert text.startswith("Papa capira: expected +8.0% next week (range +3.0% to +13.0%).")
    assert "rainfall in Oriente antioqueño 2 weeks before" in text
    assert "pushes up" in text and "pushes down" in text


def test_unknown_feature_falls_back_to_name():
    assert describe_feature("mystery_x", 1.0) == "mystery_x"
