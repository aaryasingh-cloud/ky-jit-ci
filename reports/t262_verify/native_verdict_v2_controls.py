import unittest
from native_supervisor_v2 import verdict,unique_json
def report(**kw):
    return dict(protocol=1,audit_revision=2,tier='reference_interpreter',phase='runtime',outcome='success',error_type=None,error_evidence='none',parse_completed=True,setup_completed=True,link_completed=True,evaluation_completed=True,assertions_entered=1,async_success=0,async_failure=0,async_helper_captured=False,printed_completion_markers=0,queued_jobs=0,unhandled_rejections=0,unsupported_host_calls=0)|kw
class Controls(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(verdict(report(),{},'default')[0],'pass')
        self.assertEqual(verdict(report(async_helper_captured=True,async_success=1),{'flags':['async']},'default')[0],'pass')
    def test_untrusted_print(self):
        self.assertEqual(verdict(report(async_helper_captured=True,printed_completion_markers=1),{'flags':['async']},'default')[0],'fail')
        self.assertEqual(verdict(report(async_success=1),{'flags':['async']},'default')[0],'unverified')
    def test_fail_closed(self):
        for patch in [dict(audit_revision=1),dict(protocol=2),dict(tier='compiled'),dict(async_success=True),dict(queued_jobs=-1),dict(evaluation_completed='true'),dict(outcome='incomplete'),dict(parse_completed=False),dict(setup_completed=False),dict(unhandled_rejections=1),dict(unsupported_host_calls=1),dict(async_failure=1),dict(queued_jobs=1)]:
            with self.subTest(patch=patch):self.assertNotEqual(verdict(report(**patch),{},'default')[0],'pass')
    def test_async(self):
        for count in (0,2,3):self.assertEqual(verdict(report(async_helper_captured=True,async_success=count),{'flags':['async']},'default')[0],'fail')
    def test_negative(self):
        n={'negative':{'phase':'runtime','type':'TypeError'}}
        r=report(outcome='error',error_type='TypeError',error_evidence='error_object_shape',evaluation_completed=False)
        self.assertEqual(verdict(r,n,'default')[0],'pass')
        for patch in [dict(phase='parse'),dict(phase='resolution'),dict(error_type='RangeError'),dict(error_evidence='unclassified_diagnostic'),dict(outcome='success'),dict(evaluation_completed=True),dict(queued_jobs=1)]:
            with self.subTest(patch=patch):self.assertNotEqual(verdict(r|patch,n,'default')[0],'pass')
    def test_pending_error(self):
        self.assertEqual(verdict(report(outcome='error',evaluation_completed=False,queued_jobs=1),{},'default'),('fail','native_execution_error'))
    def test_unsupported_html_dda(self):
        self.assertEqual(verdict(report(),{'features':['IsHTMLDDA']},'default'),('unverified','unsupported_IsHTMLDDA'))
    def test_parser_limits(self):
        n={'negative':{'phase':'parse','type':'SyntaxError'}}
        r=report(phase='parse',outcome='error',error_type='SyntaxError',error_evidence='parser_result',parse_completed=False,evaluation_completed=False,setup_completed=False,link_completed=False,diagnostic='1:1: expression nests too deeply (limit 128)')
        self.assertEqual(verdict(r,n,'default'),('unverified','parser_capability_or_internal_limit'))
    def test_duplicate_evidence(self):
        with self.assertRaises(ValueError):unique_json([('outcome','error'),('outcome','success')])
if __name__=='__main__':unittest.main(verbosity=2)
