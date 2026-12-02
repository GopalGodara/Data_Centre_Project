import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from INFRA.Monitoring import collect_tcn_evidence as collector


def make_conditions(
    ready="True",
    memory="False",
    disk="False",
    pid="False",
):
    heartbeat = datetime.now(timezone.utc)

    values = {
        "Ready": ready,
        "MemoryPressure": memory,
        "DiskPressure": disk,
        "PIDPressure": pid,
    }

    return [
        SimpleNamespace(
            type=name,
            status=status,
            reason="TestReason",
            message="Test condition",
            last_heartbeat_time=heartbeat,
            last_transition_time=heartbeat,
        )
        for name, status in values.items()
    ]


def make_node(conditions=None):
    return SimpleNamespace(
        status=SimpleNamespace(
            conditions=(
                make_conditions() if conditions is None else conditions
            )
        )
    )


def make_condition_data(
    ready="True",
    memory="False",
    disk="False",
    pid="False",
):
    node = make_node(
        make_conditions(ready, memory, disk, pid)
    )
    return collector.condition_evidence(node)


def make_lease_data(
    available=True,
    fresh=True,
):
    return {
        "available": available,
        "fresh": fresh,
        "renew_time": datetime.now(timezone.utc).isoformat(),
        "holder_identity": "node-a",
        "age_seconds": 5.0,
    }


class TestConditionEvidence(unittest.TestCase):

    def test_all_required_conditions_are_recorded(self):
        result = collector.condition_evidence(make_node())

        self.assertEqual(result["missing_conditions"], [])
        self.assertEqual(
            set(result["conditions"]),
            {
                "Ready",
                "MemoryPressure",
                "DiskPressure",
                "PIDPressure",
            },
        )
        self.assertFalse(result["condition_heartbeat_stale"])

    def test_missing_condition_is_reported(self):
        conditions = make_conditions()
        conditions = [
            item for item in conditions
            if item.type != "PIDPressure"
        ]

        result = collector.condition_evidence(
            make_node(conditions)
        )

        self.assertEqual(
            result["missing_conditions"],
            ["PIDPressure"],
        )
        # Missing conditions are reported independently from
        # the freshness of the heartbeats that were received.
        self.assertFalse(result["condition_heartbeat_stale"])

    def test_old_condition_heartbeat_is_diagnostic(self):
        conditions = make_conditions()
        old_time = datetime.now(timezone.utc) - timedelta(
            seconds=300
        )

        for condition in conditions:
            condition.last_heartbeat_time = old_time

        result = collector.condition_evidence(
            make_node(conditions)
        )

        self.assertTrue(result["condition_heartbeat_stale"])
        self.assertEqual(result["missing_conditions"], [])


class TestOperationalConditionAssessment(unittest.TestCase):

    def test_fresh_lease_and_ready_no_pressure(self):
        result = collector.assess_operational_condition(
            make_condition_data(),
            make_lease_data(),
        )

        self.assertEqual(result, "READY_NO_PRESSURE")

    def test_stale_lease_is_uncertain(self):
        result = collector.assess_operational_condition(
            make_condition_data(),
            make_lease_data(fresh=False),
        )

        self.assertEqual(result, "UNCERTAIN")

    def test_unavailable_lease_is_uncertain(self):
        result = collector.assess_operational_condition(
            make_condition_data(),
            make_lease_data(available=False, fresh=False),
        )

        self.assertEqual(result, "UNCERTAIN")

    def test_ready_false_is_adverse(self):
        result = collector.assess_operational_condition(
            make_condition_data(ready="False"),
            make_lease_data(),
        )

        self.assertEqual(result, "ADVERSE_CONDITION")

    def test_memory_pressure_is_adverse(self):
        result = collector.assess_operational_condition(
            make_condition_data(memory="True"),
            make_lease_data(),
        )

        self.assertEqual(result, "ADVERSE_CONDITION")

    def test_disk_pressure_is_adverse(self):
        result = collector.assess_operational_condition(
            make_condition_data(disk="True"),
            make_lease_data(),
        )

        self.assertEqual(result, "ADVERSE_CONDITION")

    def test_pid_pressure_is_adverse(self):
        result = collector.assess_operational_condition(
            make_condition_data(pid="True"),
            make_lease_data(),
        )

        self.assertEqual(result, "ADVERSE_CONDITION")

    def test_unknown_ready_condition_is_uncertain(self):
        result = collector.assess_operational_condition(
            make_condition_data(ready="Unknown"),
            make_lease_data(),
        )

        self.assertEqual(result, "UNCERTAIN")

    def test_missing_condition_is_uncertain(self):
        condition_data = make_condition_data()
        condition_data["missing_conditions"] = ["PIDPressure"]

        result = collector.assess_operational_condition(
            condition_data,
            make_lease_data(),
        )

        self.assertEqual(result, "UNCERTAIN")


class TestLeaseCollection(unittest.TestCase):

    def test_fresh_lease_is_recorded(self):
        renew_time = datetime.now(timezone.utc)

        lease = SimpleNamespace(
            spec=SimpleNamespace(
                renew_time=renew_time,
                holder_identity="node-a",
            )
        )

        coordination = Mock()
        coordination.read_namespaced_lease.return_value = lease

        result = collector.collect_node_lease(
            coordination,
            "node-a",
        )

        self.assertTrue(result["available"])
        self.assertTrue(result["fresh"])
        self.assertEqual(result["holder_identity"], "node-a")
        coordination.read_namespaced_lease.assert_called_once()

    def test_old_lease_is_not_fresh(self):
        renew_time = datetime.now(timezone.utc) - timedelta(
            seconds=300
        )

        lease = SimpleNamespace(
            spec=SimpleNamespace(
                renew_time=renew_time,
                holder_identity="node-a",
            )
        )

        coordination = Mock()
        coordination.read_namespaced_lease.return_value = lease

        result = collector.collect_node_lease(
            coordination,
            "node-a",
        )

        self.assertTrue(result["available"])
        self.assertFalse(result["fresh"])
        self.assertGreater(result["age_seconds"], 90)

    def test_missing_lease_renew_time_fails_closed(self):
        lease = SimpleNamespace(
            spec=SimpleNamespace(
                renew_time=None,
                holder_identity="node-a",
            )
        )

        coordination = Mock()
        coordination.read_namespaced_lease.return_value = lease

        result = collector.collect_node_lease(
            coordination,
            "node-a",
        )

        self.assertFalse(result["available"])
        self.assertFalse(result["fresh"])
        self.assertIn("no renewTime", result["error"])

    def test_lease_api_exception_is_captured(self):
        coordination = Mock()
        coordination.read_namespaced_lease.side_effect = (
            RuntimeError("API unavailable")
        )

        result = collector.collect_node_lease(
            coordination,
            "node-a",
        )

        self.assertFalse(result["available"])
        self.assertFalse(result["fresh"])
        self.assertIn("API unavailable", result["error"])


class TestEventCollection(unittest.TestCase):

    def test_empty_event_list_is_valid(self):
        v1 = Mock()
        v1.list_event_for_all_namespaces.return_value = (
            SimpleNamespace(items=[])
        )

        result = collector.collect_node_events(v1, "node-a")

        self.assertTrue(result["available"])
        self.assertEqual(result["events"], [])

    def test_event_api_exception_is_captured(self):
        v1 = Mock()
        v1.list_event_for_all_namespaces.side_effect = (
            RuntimeError("Events API unavailable")
        )

        result = collector.collect_node_events(v1, "node-a")

        self.assertFalse(result["available"])
        self.assertEqual(result["events"], [])
        self.assertIn("Events API unavailable", result["error"])


class TestAppendRecord(unittest.TestCase):

    def test_records_are_appended_as_jsonl(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "evidence.jsonl"

            first = {
                "node_name": "node-a",
                "collection_status": "EVIDENCE_COLLECTED",
            }
            second = {
                "node_name": "node-b",
                "collection_status": "EVIDENCE_COLLECTED",
            }

            collector.append_record(output, first)
            collector.append_record(output, second)

            lines = output.read_text().splitlines()

            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0]), first)
            self.assertEqual(json.loads(lines[1]), second)



class TestV2CollectionStatus(unittest.TestCase):

    def test_complete_requires_all_three_core_sources(self):
        result = collector.determine_collection_status(
            {"cpu": [], "ram": []},
            {"lease": {"available": True, "fresh": True}},
        )
        self.assertEqual(result, "COMPLETE")

    def test_unavailable_lease_makes_collection_partial(self):
        result = collector.determine_collection_status(
            {"cpu": [], "ram": []},
            {"lease": {"available": False, "fresh": False}},
        )
        self.assertEqual(result, "PARTIAL")

    def test_stale_but_retrieved_lease_is_complete_collection(self):
        result = collector.determine_collection_status(
            {"cpu": [], "ram": []},
            {"lease": {"available": True, "fresh": False}},
        )
        self.assertEqual(result, "COMPLETE")

    def test_telemetry_only_is_partial(self):
        result = collector.determine_collection_status(
            {"cpu": [], "ram": []},
            None,
        )
        self.assertEqual(result, "PARTIAL")

    def test_node_snapshot_only_is_partial(self):
        result = collector.determine_collection_status(
            None,
            {"lease": {"available": True, "fresh": True}},
        )
        self.assertEqual(result, "PARTIAL")

    def test_no_core_sources_is_failed(self):
        result = collector.determine_collection_status(None, None)
        self.assertEqual(result, "FAILED")


if __name__ == "__main__":
    unittest.main()
