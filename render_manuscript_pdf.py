#!/usr/bin/env python3
"""Render the working Markdown manuscript and selected exploratory figures to PDF.

This deliberately supports only the simple headings, paragraphs, bullets and inline
code/bold used in the working draft. It rejects unsupported structural Markdown so
that formatting is not silently lost. This is not a publication-ready typesetter.
"""
import argparse
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent
FIGURES = [
    ("cifar_compute_control.png", "Exploratory four-task CIFAR-100 validation control, five seeds: combined DER++ replay batch 75 versus existing adaptive. The mean approximate FLOP counts are within 0.04%, not evidence of equal complete resources. Dots are runs; large markers means; bars descriptive unadjusted 95% bootstrap CI. Buffer bytes exclude model and optimizer; replay capacities and learning rules differ; train export is not authenticated. See CIFAR100_COMPUTE_CONTROL_RU.md."),
    ("cifar_budget_resource_tradeoffs.png", "Four-task CIFAR-100 validation: accuracy versus approximate FLOPs and allocated buffer-tensor bytes, five seeds per method. Small dots represent runs; large markers are means and bars are descriptive 95% bootstrap intervals. The byte ceiling does not cover model or optimizer; compute is approximate and training protocols differ. See CIFAR100_BUDGET_PILOT_RU.md."),
    ("cifar_full_pilot.png", "Exploratory CIFAR-100 20-task validation pilot, one epoch, five seeds per method. Points represent individual runs, diamonds means and bars descriptive 95% bootstrap intervals. Buffer bytes, compute, encoder plasticity and Joint training access differ; train export is not authenticated. See CIFAR100_FULL_PROGRESS_RU.md."),
    ("cifar_budget_pilot.png", "Exploratory CIFAR-100 four-task validation pilot under an 880,000-byte replay-buffer tensor ceiling. Five seeds per method; points are runs, bars are descriptive 95% bootstrap intervals. Raw replay encoders were frozen after the first task. The ceiling excludes model, optimizer and other memory; compute and capacity differ. See CIFAR100_BUDGET_PILOT_RU.md."),
    ("cifar_joint_epochs3.png", "Joint reference on the first four CIFAR-100 tasks, three epochs, five seeds. Online fresh-batch training metrics are aggregated by epoch; final validation is measured after training. Bands denote sample SD. Joint accesses the selected tasks together and is not a guaranteed upper bound. See CIFAR100_EPOCHS_PROGRESS_RU.md."),
    ("cifar_derpp_joint_epochs3.png", "Combined-objective DER++ on the first four CIFAR-100 tasks, three wake epochs per task, five seeds. Curves show online fresh-batch metrics and post-task validation; bands denote sample SD. See CIFAR100_EPOCHS_PROGRESS_RU.md."),
    ("cifar_adaptive_epochs3.png", "Adaptive replay on the first four CIFAR-100 tasks, three wake epochs per task, five seeds. Curves show online fresh-batch metrics and post-task validation; bands denote sample SD. See CIFAR100_EPOCHS_PROGRESS_RU.md."),
]


def inline(text):
    text = html.escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'`([^`]+)`', r'<font name="DraftMono">\1</font>', text)
    return text


def build(source, output):
    fonts = Path('/usr/share/fonts/truetype/dejavu')
    for name, file in [('Draft', 'DejaVuSans.ttf'), ('DraftBold', 'DejaVuSans-Bold.ttf'), ('DraftMono', 'DejaVuSansMono.ttf')]:
        if not (fonts / file).exists():
            raise FileNotFoundError(f'Install DejaVu fonts: missing {fonts / file}')
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily('Draft', normal='Draft', bold='DraftBold', italic='Draft', boldItalic='DraftBold')
    styles = getSampleStyleSheet()
    body = ParagraphStyle('draft-body', parent=styles['BodyText'], fontName='Draft', fontSize=9, leading=14, spaceAfter=8)
    title = ParagraphStyle('draft-title', parent=body, fontName='DraftBold', fontSize=16, leading=21, spaceAfter=15)
    heading = ParagraphStyle('draft-heading', parent=body, fontName='DraftBold', fontSize=12, leading=16, spaceBefore=9, spaceAfter=6, keepWithNext=True)
    subheading = ParagraphStyle('draft-subheading', parent=heading, fontSize=10, leading=14)
    caption = ParagraphStyle('draft-caption', parent=body, fontSize=8, leading=12)
    banner = ParagraphStyle('draft-banner', parent=body, fontName='DraftBold', textColor=colors.HexColor('#9b2727'), alignment=TA_CENTER, spaceAfter=12)
    story = [Paragraph('WORKING DRAFT — EXPLORATORY RESULTS — NOT FOR SUBMISSION', banner)]
    lines = source.read_text(encoding='utf-8').splitlines()
    para = []
    def flush():
        if para:
            story.append(Paragraph(inline(' '.join(para)), body))
            para.clear()
    for line in lines:
        line = line.strip()
        if not line:
            flush()
        elif line.startswith('# '):
            flush(); story.append(Paragraph(inline(line[2:]), title))
        elif line.startswith('## '):
            flush(); story.append(Paragraph(inline(line[3:]), heading))
        elif line.startswith('### '):
            flush(); story.append(Paragraph(inline(line[4:]), subheading))
        elif line.startswith('- '):
            flush(); story.append(Paragraph('• ' + inline(line[2:]), body))
        elif line.startswith(('```', '|', '!', '>')):
            raise ValueError(f'Unsupported Markdown structure: {line[:80]}')
        else:
            para.append(line)
    flush()
    story.extend([PageBreak(), Paragraph('Appendix: exploratory pilot figures', heading),
                  Paragraph('These figures document validation pilots, not independent confirmatory test results. Source scripts and run-level data are in the accompanying repository.', body)])
    for index, (name, description) in enumerate(FIGURES, 1):
        path = ROOT / 'figures' / name
        if not path.exists():
            raise FileNotFoundError(path)
        image = Image(str(path))
        image._restrictSize(170 * mm, 115 * mm)
        story.append(KeepTogether([image, Spacer(1, 5 * mm), Paragraph(f'Figure A{index}. ' + inline(description), caption)]))
    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont('Draft', 8); canvas.setFillColor(colors.grey)
        canvas.drawString(20 * mm, 13 * mm, 'Working draft • exploratory • not for submission')
        canvas.drawRightString(A4[0] - 20 * mm, 13 * mm, str(doc.page)); canvas.restoreState()
    output.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(output), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                      topMargin=18 * mm, bottomMargin=20 * mm, title='Working manuscript revision').build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'docs/manuscript_revision.md')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/manuscript_revision_draft.pdf')
    args = parser.parse_args()
    build(args.source, args.output)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
