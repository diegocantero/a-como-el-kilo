from datetime import date

from preciocentral.adapters.sipsa_catalog import candidate_names, extract_old_entries


def test_candidate_names_cover_known_recent_patterns():
    assert "anex-SIPSASemanal-28nov04dic-2026.xlsx" in candidate_names(date(2026, 11, 28))
    assert "anex-SIPSASemanal-7nov13nov-2026.xlsx" in candidate_names(date(2026, 11, 7))


def test_extract_old_entries_reads_label_before_link():
    html = ('<td>14 al 20 de diciembre de 2013</td><td>Boletín '
            '<a href="/files/investigaciones/agropecuario/sipsa/Anexo_Bol_Semanal_dic14_2013.xls">x</a></td>')
    (e,) = extract_old_entries(html, 2013)
    assert e.file_name == "Anexo_Bol_Semanal_dic14_2013.xls"
    assert e.period_code == "2013-12-14"
    assert e.url.startswith("https://www.dane.gov.co/files/")
