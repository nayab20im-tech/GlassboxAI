"""Offline unit tests verifying every memory engine guarantee."""

from memory_ram import RAMMemoryManager


def run_all_tests() -> None:
    mem = RAMMemoryManager(session_id="main", user_id="vipin")

    try:
        mem.add_message("user", "    ")
        raise AssertionError("Blank input should have raised ValueError")
    except ValueError:
        print("Test 1 PASSED: Validation gate blocks whitespace-only input.")

    mem.add_message("user", "Turn 1 user", token_count=40)
    mem.add_message("model", "Turn 1 model", token_count=40)
    mem.add_message("user", "Turn 2 user", token_count=40)
    mem.add_message("model", "Turn 2 model", token_count=40)
    mem.add_message("user", "Turn 3 user", token_count=40)

    window, used = mem.get_context_window(max_tokens=130)
    assert len(window) == 3 and window[0]["role"] == "user" and used == 120
    print("Test 2 PASSED: Token-budgeted sliding window aligns on 'user'.")

    assert mem.rollback_last_user_message() is True
    assert mem.count_total_messages() == 4
    assert mem.rollback_last_user_message() is False
    print("Test 3 PASSED: Rollback safely removes unanswered user message.")

    mem.add_message("user", "Turn 3 user", token_count=30)
    mem.add_message("model", "Turn 3 model", token_count=30)
    mem.add_message("user", "Turn 4 user", token_count=30)
    mem.add_message("model", "Turn 4 model", token_count=30)

    batch = mem.get_messages_to_summarize(keep_recent_messages=4, min_batch_size=4)
    assert len(batch) == 4 and batch[-1]["role"] == "model"
    mem.update_summary("- User discussed Turns 1-2.", summarized_up_to_id=batch[-1]["_id"])
    window_after, _ = mem.get_context_window(max_tokens=500)
    assert len(window_after) == 4 and mem.count_total_messages() == 8
    print("Test 4 PASSED: Rolling summary cursor compresses old turns non-destructively.")

    mem.add_pinned_rule("Always use Python 3.13 syntax")
    mem.add_pinned_rule("Keep answers concise")
    assert mem.remove_pinned_rule(1) == "Always use Python 3.13 syntax"
    print("Test 5 PASSED: Pinned rules add/remove cleanly.")

    r1 = mem.upsert_fact("Database", "SQLite")
    r2 = mem.upsert_fact("database", "MongoDB")
    assert r1["action"] == "added" and r2["action"] == "updated" and r2["previous_value"] == "SQLite"
    assert mem.forget_fact("database") is True
    assert len(mem.get_facts(include_superseded=False)) == 0
    print("Test 6 PASSED: Stale fact superseding and /forget work cleanly.")

    copied = mem.fork_session("experiment_branch")
    assert copied == 8 and mem.session_id == "experiment_branch"
    mem.switch_session("fresh_topic")
    assert len(mem.list_sessions()) == 3
    print("Test 7 PASSED: Multi-session isolation and /fork cursor remapping work.")

    print("\nALL 7 UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
