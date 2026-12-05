"""Tool functions with the database faked."""

from ticketpilot import tools


def test_machine_status_known_and_unknown(fake_db):
    assert tools.get_machine_status("vm-102")["status"] == "error"
    assert "error" in tools.get_machine_status("VM-999")


def test_stock_no_match_lists_known_sites(fake_db):
    assert tools.get_stock("Paris", "salad")["items"][0]["quantity"] == 0
    miss = tools.get_stock("Marseille", "salad")
    assert miss["items"] == [] and "Lyon-Part-Dieu" in miss["known_sites"]


def test_check_intervention_validation(fake_db):
    assert tools.check_intervention("VM-102", "high", "jam") == {"ok": True}
    assert "error" in tools.check_intervention("VM-102", "urgent", "jam")
    assert "error" in tools.check_intervention("VM-102", "high", "  ")
    assert "error" in tools.check_intervention("VM-999", "high", "jam")
    assert fake_db == []  # validation never writes
