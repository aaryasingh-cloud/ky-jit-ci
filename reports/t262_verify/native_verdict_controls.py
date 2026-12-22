"""Failure injection for supervisor rules; not a substitute for engine tests."""
import unittest
from native_supervisor import verdict
def report(**kw):
    return dict(protocol=1,tier='reference_interpreter',phase='runtime',outcome='success',error_type=None,error_evidence='none',parse_completed=True,setup_completed=True,link_completed=True,evaluation_completed=True,assertions_entered=1,async_success=0,async_failure=0,queued_jobs=0,unhandled_rejections=0,unsupported_host_calls=0)|kw
class Controls(unittest.TestCase):
    def test_positive(self):self.assertEqual(verdict(report(),{},'default')[0],'pass')
    def test_faults(self):
        for patch in [dict(protocol=2),dict(tier='compiled'),dict(unsupported_host_calls=1),dict(unhandled_rejections=1),dict(queued_jobs=1),dict(phase='setup'),dict(outcome='error'),dict(parse_completed=False),dict(setup_completed=False),dict(evaluation_completed=False),dict(async_failure=1)]:
            with self.subTest(patch=patch):self.assertNotEqual(verdict(report(**patch),{},'default')[0],'pass')
    def test_async(self):
        for count in (0,2,3):self.assertEqual(verdict(report(async_success=count),{'flags':['async']},'default')[0],'fail')
        self.assertEqual(verdict(report(async_success=1),{'flags':['async']},'default')[0],'pass')
    def test_negative(self):
        m={'negative':{'phase':'runtime','type':'TypeError'}}
        r=report(outcome='error',error_type='TypeError',error_evidence='error_object_shape',evaluation_completed=False)
        self.assertEqual(verdict(r,m,'default')[0],'pass')
        for patch in [dict(phase='parse'),dict(phase='resolution'),dict(error_type='RangeError'),dict(error_evidence='unclassified_diagnostic'),dict(outcome='success'),dict(setup_completed=False),dict(unhandled_rejections=1)]:
            with self.subTest(patch=patch):self.assertNotEqual(verdict(r|patch,m,'default')[0],'pass')
    def test_pending_error_order(self):
        self.assertEqual(verdict(report(outcome='error',queued_jobs=1),{},'default'),('fail','native_execution_error'))
        self.assertEqual(verdict(report(async_failure=1,queued_jobs=1),{'flags':['async']},'default'),('fail','async_failure'))
        self.assertEqual(verdict(report(queued_jobs=1),{},'default'),('unverified','pending_jobs'))
        self.assertEqual(verdict(report(outcome='error',queued_jobs=1,unsupported_host_calls=1),{},'default'),('unverified','unsupported_host'))
        m={'negative':{'phase':'runtime','type':'TypeError'}}
        r=report(outcome='error',queued_jobs=1,error_type='TypeError',error_evidence='error_object_shape',evaluation_completed=False)
        self.assertEqual(verdict(r,m,'default'),('unverified','pending_jobs'))
        self.assertEqual(verdict(r|dict(error_type='RangeError'),m,'default'),('fail','wrong_error_type'))
    def test_module(self):
        self.assertNotEqual(verdict(report(link_completed=False),{},'module')[0],'pass')
if __name__=='__main__':unittest.main(verbosity=2)
