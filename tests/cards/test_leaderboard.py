from farabi.cards.leaderboard import build_leaderboard
from farabi.cards.schema import ExperimentCard, Result, save_card


def write_card(experiments_dir, card_id, track, status, verified_by="verifier-1"):
    result = None
    if status is not None:
        result = Result(
            status=status, scores={"toolcall_accuracy": 0.5}, peak_vram_mib=6000.0,
            tokens_per_s=30.0, gpu_hours=1.0, notes="", verified_by=verified_by,
        )
    card = ExperimentCard(
        id=card_id, track=track, axis="A", rung="probe",
        hypothesis="h", change="c", metric="toolcall_accuracy",
        win_margin="interval excludes zero", gpu_budget_hours=1.0,
        baseline_id=None, result=result,
    )
    save_card(card, experiments_dir / card_id / "card.yaml")


def row_index(lines, card_id):
    return next(i for i, line in enumerate(lines) if line.startswith(f"| {card_id} "))


def test_leaderboard_groups_by_track_and_sorts_by_status(tmp_path):
    # cards are written in an order that differs from the expected row order
    write_card(tmp_path, "x-failed", "farabi-0", "failed")
    write_card(tmp_path, "x-loss", "farabi-0", "loss")
    write_card(tmp_path, "x-win", "farabi-0", "win")
    write_card(tmp_path, "x-tie", "farabi-0", "tie")
    write_card(tmp_path, "e-win", "explore", "win")
    md = build_leaderboard(tmp_path)
    lines = md.splitlines()

    farabi_header = lines.index("## farabi-0")
    explore_header = lines.index("## explore")
    order = [row_index(lines, i) for i in ("x-win", "x-tie", "x-loss", "x-failed")]
    assert order == sorted(order)
    assert farabi_header < order[0] and order[-1] < explore_header
    assert explore_header < row_index(lines, "e-win")


def test_leaderboard_marks_unverified_wins(tmp_path):
    write_card(tmp_path, "x-win", "farabi-0", "win", verified_by=None)
    lines = build_leaderboard(tmp_path).splitlines()
    assert "unverified" in lines[row_index(lines, "x-win")]


def test_leaderboard_with_no_cards_says_so(tmp_path):
    assert "No experiments yet" in build_leaderboard(tmp_path)


def test_leaderboard_lists_cards_without_results_as_pending(tmp_path):
    write_card(tmp_path, "x-new", "farabi-0", None)
    lines = build_leaderboard(tmp_path).splitlines()
    assert "pending" in lines[row_index(lines, "x-new")]
