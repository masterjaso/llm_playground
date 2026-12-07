from scripts.flashmini_1b_kaggle_worker import _smoke_stage


class CapturingStatus:
    def __init__(self):
        self.events = []

    def emit(self, event, **values):
        self.events.append((event, values))


def test_smoke_stage_records_the_operation_and_context():
    status = CapturingStatus()

    _smoke_stage(status, "backward_start", smoke_step=2)

    assert status.events == [
        (
            "smoke_stage",
            {
                "phase": "xla_compile",
                "smoke_operation": "backward_start",
                "smoke_step": 2,
            },
        )
    ]


def test_smoke_stage_is_optional_for_local_callers():
    _smoke_stage(None, "complete")
