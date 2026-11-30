import unittest

from scripts import train_lora_fixedpad as fixedpad


class FixedPadTests(unittest.TestCase):
    def test_fixed_pad_batch_length_always_uses_max_seq(self):
        self.assertEqual(fixedpad.batch_length_for([128, 734], 1152), 1152)
        self.assertEqual(fixedpad.batch_length_for([1152], 1152), 1152)

    def test_fixed_pad_truncates_lengths_to_max_seq(self):
        self.assertEqual(fixedpad.truncated_lengths([100, 1200], 1152), [100, 1152])


if __name__ == "__main__":
    unittest.main()
