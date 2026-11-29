#!/usr/bin/env python3
"""Regression checks for the parent auditor using copied real smoke artifacts."""
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from audit_generation import audit

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'capture-prototype/run-generation-initial-smoke1'


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)/'copy'
        shutil.copytree(SOURCE,self.d)

    def manifest(self,change):
        p=self.d/'manifest.json';m=json.loads(p.read_text());change(m);p.write_text(json.dumps(m))

    def events(self,change):
        p=self.d/'generation.jsonl';rows=[json.loads(l) for l in p.read_text().splitlines()]
        change(rows);p.write_text(''.join(json.dumps(r)+'\n' for r in rows))

    def test_original(self):
        self.assertTrue(audit(self.d)['artifacts_valid'])

    def test_seed_mismatch(self):
        self.manifest(lambda m:m['generation_details'].update(seed_effective=12))
        with self.assertRaises(AssertionError):audit(self.d)

    def test_changed_raw(self):
        p=self.d/'generated.raw';p.write_bytes(b'X'+p.read_bytes()[1:])
        with self.assertRaises(AssertionError):audit(self.d)

    def test_wrong_decode_position(self):
        self.events(lambda rows:rows[0].update(decode_position=999))
        with self.assertRaises(AssertionError):audit(self.d)

    def test_false_eog(self):
        self.events(lambda rows:rows[0].update(eog=True))
        with self.assertRaises(AssertionError):audit(self.d)

    def test_wrong_computed_count(self):
        self.manifest(lambda m:m['computed_tokens'].update(count=1))
        with self.assertRaises(AssertionError):audit(self.d)

    def test_nonfinite_logits(self):
        p=self.d/'logits.f32';p.write_bytes(struct.pack('=f',float('nan'))+p.read_bytes()[4:])
        with self.assertRaises(AssertionError):audit(self.d)

    def test_wrong_cap_count(self):
        self.manifest(lambda m:m['generation_details'].update(max_tokens=33))
        with self.assertRaises(AssertionError):audit(self.d)

    def test_false_success_manifest(self):
        (self.d/'failure.json').write_text('{}')
        with self.assertRaises(AssertionError):audit(self.d)

    def test_real_eog(self):
        report=audit(ROOT/'capture-prototype/run-generation-initial-tw-direct-fr')
        self.assertTrue(report['artifacts_valid'])
        self.assertEqual(report['stop_reason'],'eog')
        self.assertEqual(report['sampled_tokens'],report['decoded_tokens']+1)


if __name__=='__main__':unittest.main()
