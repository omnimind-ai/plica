"""CPU-only regression tests for dual-rank weight accounting."""
import unittest

from dual_report import check_transfer, normalize_local_hits


class DualReportTest(unittest.TestCase):
    def test_local_hit_formats(self):
        fill = dict(index=4, step=1, local_fill=512, local_read=True, file_bytes=4096)
        for legacy in (True, False):
            hit = dict(index=4, step=2, local_resident=True, local_read=legacy,
                       network_bytes=0, disk_s=0, bytes=512, file_bytes=512 if legacy else 0)
            normalize_local_hits([fill, hit])
            self.assertFalse(hit['local_read'])
            self.assertEqual(fill['file_bytes'] + hit['file_bytes'], 4096)
            for bad in (dict(index=8), dict(network_bytes=1), dict(disk_s=1), dict(file_bytes=1)):
                with self.assertRaises(AssertionError):
                    normalize_local_hits([fill, dict(hit, **bad)])

    def test_transfer_sizes(self):
        size = 3843950280
        row = dict(index=2, step=1, network_bytes=size, fill=size, bytes=size)
        check_transfer(row, [])
        legacy = dict(row, bytes=size-80)
        check_transfer(legacy, ['w4a8_moe'])
        with self.assertRaises(AssertionError):
            check_transfer(legacy, ['fp8_dense'])
        for bad in (dict(bytes=size-79), dict(network_bytes=size-1), dict(step=2),
                    dict(fill=0), dict(index=0)):
            with self.assertRaises(AssertionError):
                check_transfer(dict(legacy, **bad), ['w4a8_moe'])


if __name__ == '__main__':
    unittest.main()
