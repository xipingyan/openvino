#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RT-7: unit tests of the legacy retirement rule of check_op_completeness.py (R6).

The rule pairs `legacy_aliases` (the legacy IR versions an op reads) with `legacy_retire_in` (the first OpenVINO release
in which the readers are removed), and expires the aliases once the release under test reaches that date. The cases here
are the ones a rewrite of the checker is most likely to break: a missing date, a malformed date, a date without aliases,
and an expired vs. a not-yet-expired `--ov-version` (the boundary itself and one patch release before it).
"""

import unittest

import check_op_completeness as checker


class LegacyRetirement(unittest.TestCase):
    def errors(self, **op):
        return checker.check_legacy_retirement({"type": "Op", **op}, (2027, 3, 0))

    def test_no_legacy_keys_is_valid(self):
        self.assertEqual(self.errors(), [])

    def test_missing_legacy_retire_in_is_rejected(self):
        errors = self.errors(legacy_aliases=["extension"])
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("legacy_retire_in", errors[0])

    def test_malformed_legacy_retire_in_is_rejected(self):
        # A bare major (`2028`) has no meaning against OpenVINO releases, and a list is not a release either.
        for malformed in ("2028", "2028.0.0.0", "next", "", ["2028.0"]):
            errors = self.errors(legacy_aliases=["extension"], legacy_retire_in=malformed)
            self.assertEqual(len(errors), 1, (malformed, errors))
            self.assertIn("legacy_retire_in must be", errors[0], (malformed, errors))

    def test_legacy_retire_in_without_legacy_aliases_is_rejected(self):
        errors = self.errors(legacy_retire_in="2028.0")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("no legacy_aliases", errors[0])

    def test_one_item_flow_list_is_a_list(self):
        self.assertEqual(self.errors(legacy_aliases=["extension"], legacy_retire_in="2028.0"), [])

    def test_bare_string_legacy_aliases_is_rejected(self):
        errors = self.errors(legacy_aliases="extension", legacy_retire_in="2028.0")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("legacy_aliases must be a non-empty list", errors[0])

    def test_a_not_yet_reached_retirement_is_valid(self):
        self.assertEqual(self.errors(legacy_aliases=["extension"], legacy_retire_in="2027.4"), [])

    def test_a_reached_retirement_is_expired(self):
        errors = self.errors(legacy_aliases=["extension"], legacy_retire_in="2027.3")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("expired", errors[0])

    def test_an_unknown_ov_version_fails_when_legacy_aliases_present(self):
        errors = checker.check_legacy_retirement(
            {"type": "Op", "legacy_aliases": ["extension"], "legacy_retire_in": "2020.1"}, None)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("OpenVINO version is unknown", errors[0])


class LegacyRetirementVersionBoundary(unittest.TestCase):
    """The release under test decides: the same entry is valid or expired depending on --ov-version."""

    OP = {"type": "Op", "legacy_aliases": ["extension"], "legacy_retire_in": "2028.0"}

    def test_2027_9_9_passes(self):
        self.assertEqual(checker.check_legacy_retirement(self.OP, checker.parse_version("2027.9.9")), [])

    def test_2028_0_fails(self):
        errors = checker.check_legacy_retirement(self.OP, checker.parse_version("2028.0"))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("expired", errors[0])

    def test_2028_0_0_is_the_same_release_as_2028_0(self):
        self.assertTrue(checker.check_legacy_retirement(self.OP, checker.parse_version("2028.0.0")))

    def test_the_version_of_this_tree_is_evaluated_by_default(self):
        # main() reads the version of the tree when --ov-version is absent: the pair must be well formed on that path too.
        if checker.detect_ov_version() is None:
            self.skipTest("the OpenVINO version of this tree is not available")
        ops, bridge = checker.parse_ops(checker.EXT_DIR / "ops.yaml")
        for op in ops + bridge:
            for error in checker.check_legacy_retirement(op, checker.detect_ov_version()):
                self.assertNotIn("must be", error, error)


if __name__ == "__main__":
    unittest.main()
