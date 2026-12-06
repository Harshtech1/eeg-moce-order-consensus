# CPU integration test report · 3 December 2026

Using .venv-eegmoce-training and EEG_MOCE_UPSTREAM pointing to the sibling pinned checkout, unittest discovery ran 19 tests and checks/test_cpu_audit.py ran another 8. Total 27 passed, 0 failed, 0 skipped. Twenty historical fold receipts also passed. No clone or installation was required.

Tests cover full input shapes and backward, optimizer membership, baseline and adaptive attention, both installed Order Consensus layers, a checkpoint round trip, unlabeled buffer refit, peer exchange, feasible transferred mass, identity/reference cases, disagreement veto, finite gradients and Lorentz membership. One-step, matched-mass and query-skip share the implementation. Numerical equation fixtures and full-model checks have different scope. A test that some gradients exist does not prove that every state changes the prediction. Training of the research arms on EAV remains pending.

The two newly executed historical CPU validation replays passed checkpoint tensor equality, fold-0 validation BA and macro-F1. Both failed the separate fixed absolute cross-entropy tolerance of 1e−8. Keep these as failures alongside the passing unit tests. [Replay analysis](../round_02/CHECKPOINT_REPLAY_ANALYSIS.md) · [Commands](EXACT_RUN_COMMANDS.md)
