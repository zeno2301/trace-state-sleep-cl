import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec('reportlab') and importlib.util.find_spec('pypdf'),
                     'optional PDF rendering/test dependencies not installed')
class ManuscriptRenderTests(unittest.TestCase):
    def test_pdf_contains_draft_and_appendix(self):
        from pypdf import PdfReader
        from render_manuscript_pdf import ROOT, build
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'draft.pdf'
            build(ROOT / 'docs/manuscript_revision.md', output)
            pages = PdfReader(output).pages
            text = '\n'.join(p.extract_text() for p in pages)
            for required in ('WORKING DRAFT', 'References', 'Appendix: exploratory pilot figures', 'Figure A7'):
                self.assertIn(required, text)

    def test_unsupported_structure_fails_loudly(self):
        from render_manuscript_pdf import build
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'invalid.md'
            source.write_text('# Heading\n\n| not | a | supported | table |\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Unsupported Markdown'):
                build(source, Path(tmp) / 'invalid.pdf')


if __name__ == '__main__':
    unittest.main()
