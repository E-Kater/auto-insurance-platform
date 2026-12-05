"""Received-packet causality, connectivity and persistent FNOL handoff."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import pandas as pd

from src.claims_agent import build_claim_queue
from src.telemetry_monitor import prepare_stream, received_snapshot, register_monitor_action
from src.workflow_store import WorkflowStore


ROOT = Path(__file__).resolve().parents[1]


def packets(stop=20, impact=20):
    """An impact after motion; optionally delay the stop or omit the impact."""
    return pd.DataFrame([{"trip_id": "T001", "timestamp": pd.Timestamp("2026-12-01 08:10:00") + pd.Timedelta(seconds=i),
                          "lat": 55.75, "lon": 37.6, "speed_kmh": 40 if i < stop else 0,
                          "accel_x": 0, "accel_z": 4 if i == impact else 0, "gyro_z": 0}
                         for i in range(41)])


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="tracker_test_")
        self.addCleanup(self.directory.cleanup)
        self.store = WorkflowStore(Path(self.directory.name) / "workflow.sqlite3")
        self.stream = prepare_stream(packets(), "T001")

    def action(self, kind, indices, cursor):
        return {"trip_id": "T001", "revision": self.stream["revision"], "kind": kind,
                "received_indices": indices, "cursor": cursor}

    def test_future_and_malformed_packets_cannot_confirm_incident(self):
        self.assertFalse(received_snapshot(self.stream, list(range(20)), 19)["events"])
        for indices, cursor in ((list(range(21)), 19), ([0, 0], 20), ([True], 20), ([100], 20), ([0], float('nan'))):
            with self.assertRaises(ValueError):
                received_snapshot(self.stream, indices, cursor)
        with self.assertRaisesRegex(ValueError, "не подтверждён"):
            register_monitor_action(self.stream, self.action("CRASH", list(range(20)), 19), "C001", self.store)
        self.assertFalse(self.store.all("tracker"))

    def test_impact_requires_received_motion_and_stop_within_two_seconds(self):
        stream = prepare_stream(packets(stop=22), "T001")
        self.assertFalse(received_snapshot(stream, list(range(22)), 21)["events"])
        crash = received_snapshot(stream, list(range(23)), 22)["events"][0]
        self.assertEqual((crash['type'], crash['incident_at'], crash['confirmed_at']),
                         ('CRASH', '2026-12-01 08:10:20', '2026-12-01 08:10:22'))
        # A parked impact, a missed impact, or a late stop do not constitute a crash.
        parked = prepare_stream(packets(stop=0), "T001")
        late = prepare_stream(packets(stop=23), "T001")
        self.assertFalse(received_snapshot(parked, list(range(41)), 40)["events"])
        self.assertFalse(received_snapshot(late, list(range(41)), 40)["events"])
        self.assertFalse(received_snapshot(self.stream, [*range(20), *range(21, 41)], 40)["events"])

    def test_loss_is_not_crash_and_recovery_is_audited_once(self):
        loss = self.action("NO_SIGNAL", list(range(6)), 20)
        first = register_monitor_action(self.stream, loss, "C001", self.store)
        self.assertTrue(first['created'])
        self.assertFalse(register_monitor_action(self.stream, loss, "C001", self.store)['created'])
        self.assertIsNone(self.store.get('tracker', first['event_id'])['payload']['case_id'])
        restored = self.action("RESTORED", [*range(6), 21], 21)
        register_monitor_action(self.stream, restored, "C001", self.store)
        register_monitor_action(self.stream, restored, "C001", self.store)
        record = self.store.get('tracker', first['event_id'])
        self.assertEqual(record['payload']['status'], 'RESOLVED')
        self.assertEqual(len(self.store.history('tracker', first['event_id'])), 2)
        with self.assertRaisesRegex(ValueError, "не подтверждено"):
            register_monitor_action(self.stream, self.action("RESTORED", list(range(22)), 21), "C001", self.store)

    def test_new_crash_joins_existing_queue_without_reading_future_evidence(self):
        data = {name: pd.read_csv(ROOT / 'data' / f'{name}.csv')
                for name in ('clients', 'policies', 'trips', 'telemetry', 'events')}
        data['telemetry'] = pd.concat([data['telemetry'].loc[data['telemetry'].trip_id.ne('T001')], packets()], ignore_index=True)
        initial = deepcopy(data)
        event = self.action('CRASH', list(range(21)), 20)
        result = register_monitor_action(self.stream, event, 'C001', self.store)
        self.assertTrue(result['created'])
        self.assertFalse(register_monitor_action(self.stream, event, 'C001', self.store)['created'])
        cases = build_claim_queue(data, self.store)
        self.assertEqual(len(cases), 4)
        new = next(case for case in cases if case['trip_id'] == 'T001')
        self.assertEqual(new['case_id'], 'FNOL-T001')
        checks = {item['key']: item['ok'] for item in new['checks']}
        self.assertTrue(checks['sensors'])
        self.assertFalse(checks['telemetry'])  # +10 s has not arrived yet.
        event = self.action('OPEN_CASE', list(range(31)), 30)
        register_monitor_action(self.stream, event, 'C001', self.store)
        refreshed = next(case for case in build_claim_queue(data, self.store) if case['trip_id'] == 'T001')
        self.assertTrue(next(item['ok'] for item in refreshed['checks'] if item['key'] == 'telemetry'))
        register_monitor_action(self.stream, self.action('CRASH', list(range(21)), 20), 'C001', self.store)
        preserved = next(case for case in build_claim_queue(data, self.store) if case['trip_id'] == 'T001')
        self.assertTrue(next(item['ok'] for item in preserved['checks'] if item['key'] == 'telemetry'))
        self.assertEqual(len(self.store.history('tracker', result['event_id'])), 1)
        for name in data:
            pd.testing.assert_frame_equal(data[name], initial[name])

    def test_original_crashes_match_backend_and_browser_receiver(self):
        telemetry = pd.read_csv(ROOT / 'data/telemetry.csv')
        streams = [prepare_stream(telemetry, trip_id) for trip_id in ('T013', 'T016', 'T019')]
        expected = []
        for stream in streams:
            hit = next(p for p in stream['samples'] if p['accel_z'] > 3)
            before = list(range(hit['seq']))
            self.assertFalse(received_snapshot(stream, before, hit['t']-1)['events'])
            events = received_snapshot(stream, [*before, hit['seq']], hit['t'])['events']
            self.assertEqual(len(events), 1)
            expected.append(events[0]['incident_at'])
        if not shutil.which('node'):
            self.skipTest('Node is needed only for testing the browser receiver')
        script = """
const {PacketReceiver}=require(process.argv[1]);
let input='';process.stdin.on('data',d=>input+=d);process.stdin.on('end',()=>{
 const results=JSON.parse(input).map(s=>{const r=new PacketReceiver(s.limits);
 s.samples.forEach(p=>r.receive(p));return r.events.filter(e=>e.type==='CRASH').map(e=>e.incident_at);});
 console.log(JSON.stringify(results));});
"""
        result = subprocess.run(['node', '-e', script, str(ROOT / 'src/components/tracker_monitor/receiver.js')],
                                input=json.dumps(streams), text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout), [[at] for at in expected])

    def test_browser_receiver_does_not_infer_crash_from_silence_or_parked_jolt(self):
        if not shutil.which('node'):
            self.skipTest('Node is needed only for testing the browser receiver')
        streams = [prepare_stream(packets(stop=0), 'T001'), self.stream]
        script = """
const {PacketReceiver}=require(process.argv[1]);let input='';
process.stdin.on('data',d=>input+=d);process.stdin.on('end',()=>{
 const [parked,s]=JSON.parse(input),a=new PacketReceiver(s.limits),b=new PacketReceiver(s.limits);
 parked.samples.forEach(p=>a.receive(p));s.samples.slice(0,6).forEach(p=>b.receive(p));
 b.tick(20);b.receive(s.samples[21]);
 console.log(JSON.stringify([a.events.map(e=>e.type),b.events.map(e=>e.type)]));});
"""
        result = subprocess.run(['node', '-e', script, str(ROOT / 'src/components/tracker_monitor/receiver.js')],
                                input=json.dumps(streams), text=True, capture_output=True, check=True)
        parked, loss = json.loads(result.stdout)
        self.assertNotIn('CRASH', parked)
        self.assertEqual(loss, ['NO_SIGNAL', 'RESTORED'])


if __name__ == '__main__':
    unittest.main()
