"""Generate a reproducible 10-PDF synthetic university intelligence dataset.

Run: uv add reportlab
     uv run python generate_university_pdfs.py

By default, copies the existing SCU-F baseline PDF if found, and creates nine
other PDFs. Otherwise generates a clearly labelled replacement baseline.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import shutil

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether

OUTPUT = Path('data/research_pdfs')
BASELINE = Path('data/fictional_university_ai_strategy_2026.pdf')
BASELINE_NAME = BASELINE.name

STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle(name='DocTitleX', parent=STYLES['Title'], fontName='Helvetica-Bold', fontSize=17, leading=21, spaceAfter=12, textColor=colors.HexColor('#19354A')))
STYLES.add(ParagraphStyle(name='SectionX', parent=STYLES['Heading2'], fontSize=11.5, leading=15, spaceBefore=13, spaceAfter=7, textColor=colors.HexColor('#19354A')))
STYLES.add(ParagraphStyle(name='BodyX', parent=STYLES['BodyText'], fontSize=9.5, leading=14, spaceAfter=9))
STYLES.add(ParagraphStyle(name='SmallX', parent=STYLES['BodyText'], fontSize=8, leading=11, textColor=colors.HexColor('#526372')))


def footer(canvas, doc):
    canvas.saveState()
    w, _ = doc.pagesize
    canvas.setFont('Helvetica', 7)
    canvas.setFillColor(colors.HexColor('#667788'))
    canvas.drawString(42, 32, 'FICTIONAL / SYNTHETIC DATA - INSIGHTFORGE TESTING ONLY')
    canvas.drawRightString(w - 42, 32, f'Page {doc.page}')
    canvas.restoreState()


def para(s, style='BodyX'):
    return Paragraph(escape(str(s)), STYLES[style])


def create_pdf(path, title, institution, date, sections):
    doc = SimpleDocTemplate(str(path), pagesize=(595.28, 841.89), rightMargin=46, leftMargin=46, topMargin=50, bottomMargin=55)
    story = [para(title, 'DocTitleX'), para(f'{institution} | {date} | Synthetic research document', 'SmallX'), Spacer(1, 14)]
    for idx, section in enumerate(sections, 1):
        story.append(para(f'{idx}. {section["heading"]}', 'SectionX'))
        for text in section.get('paragraphs', []):
            story.append(para(text))
        for table_spec in section.get('tables', []):
            headers, rows = table_spec
            data = [[para(c, 'SmallX') for c in headers]] + [[para(c, 'SmallX') for c in row] for row in rows]
            table = Table(data, colWidths=[(503.28 / len(headers))] * len(headers), repeatRows=1, hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E5EFF6')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F6F9FB')]),
                ('GRID', (0, 0), (-1, -1), 0.35, colors.HexColor('#CBD5DD')),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('LEFTPADDING', (0, 0), (-1, -1), 7),
                ('RIGHTPADDING', (0, 0), (-1, -1), 7),
                ('TOPPADDING', (0, 0), (-1, -1), 7),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
            ]))
            story.append(table)
            story.append(Spacer(1, 12))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def sec(heading, *paragraphs, tables=None):
    return {'heading': heading, 'paragraphs': list(paragraphs), 'tables': tables or []}


def build_dataset():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    baseline_dest = OUTPUT / BASELINE_NAME
    if BASELINE.exists() and BASELINE.resolve() != baseline_dest.resolve():
        shutil.copy2(BASELINE, baseline_dest)
        print(f'COPIED existing baseline: {baseline_dest}')
    elif not baseline_dest.exists():
        create_pdf(baseline_dest, 'Artificial Intelligence Strategy 2026-2028', 'Southern Crossbridge University (SCU-F)', '15 July 2026', [
            sec('Executive summary', 'SCU-F approved a three-year AI transformation program with total planned investment of AUD 8.4 million. Priorities include governance, student services, teaching, and staff capability.'),
            sec('Funding and milestones', 'Amounts below are AUD millions and are entirely fictional.', tables=[(['Workstream', '2026', '2027', '2028'], [
                ['Governance and security', '0.7', '0.5', '0.4'], ['Student services', '0.8', '1.4', '0.8'], ['Teaching and learning', '0.4', '0.9', '0.6'], ['Infrastructure and training', '0.6', '1.1', '0.2'], ['Total', '2.5', '3.9', '2.0']])]),
            sec('Delivery timeline', 'February 2027: Compass Student Assistant pilot for 2,500 consenting students. July 2027: AI Teaching Studio launch. December 2027: 600 staff trained.'),
            sec('Governance and risk', 'Risk R-04 is incorrect advice from generative AI. Controls include approved retrieval sources, human escalation, and monthly quality reviews.'),
        ])
        print(f'CREATED fallback baseline: {baseline_dest}')

    specs = [
        ('02_scuf_annual_report_2025.pdf', 'Annual Report 2025', 'Southern Crossbridge University (SCU-F)', '31 March 2026', [
            sec('Institutional overview', 'SCU-F enrolled 18,400 students in 2025, including 3,100 international students. These values are invented for benchmarking.'),
            sec('Student performance', 'Student satisfaction was 3.8 out of 5. First-year retention was 82 percent.', tables=[(['Measure', '2024', '2025'], [['Students enrolled', '17,900', '18,400'], ['International students', '2,900', '3,100'], ['First-year retention', '80%', '82%'], ['Student satisfaction', '3.7/5', '3.8/5']])]),
            sec('Financial summary', 'Total operating revenue in 2025 was AUD 312 million. The university had not yet approved the 2026-2028 AI strategy at the 2025 reporting date.', tables=[(['Item', '2025 (AUD m)'], [['Operating revenue', '312'], ['Operating expenses', '302'], ['Operating surplus', '10']])]),
        ]),
        ('03_scuf_ai_progress_report_2027.pdf', 'AI Implementation Progress Report 2027', 'Southern Crossbridge University (SCU-F)', '30 September 2027', [
            sec('Status overview', 'The approved 2026-2028 AI transformation envelope remains AUD 8.4 million. The report tracks delivery progress rather than revising the approved budget.'),
            sec('Compass Student Assistant pilot', 'The pilot began in February 2027 with 2,500 consenting students. By September, 2,180 students had used the service. Correct-answer rate measured on a curated evaluation set was 88 percent against a 90 percent target.'),
            sec('Delivery milestones', 'The AI Teaching Studio launched in July 2027. Staff training reached 410 people by September 2027 against a target of 600 by December 2027.', tables=[(['Milestone', 'Target', 'Status as of Sep 2027'], [['Compass pilot', 'Feb 2027', 'Started Feb 2027'], ['Teaching Studio', 'Jul 2027', 'Launched Jul 2027'], ['Staff trained', '600 by Dec 2027', '410 trained']])]),
            sec('Risk and mitigation', 'Risk R-04 remains open because the pilot correct-answer rate is below target. Additional retrieval evaluation and human review are scheduled.'),
        ]),
        ('04_scuf_responsible_ai_policy.pdf', 'Responsible AI Governance Policy', 'Southern Crossbridge University (SCU-F)', '1 October 2026', [
            sec('Purpose and scope', 'This policy applies to student-facing generative AI, internal productivity tools, and teaching support. It does not authorise automated admission, grading, or disciplinary decisions.'),
            sec('Data protection', 'Student records require approved access controls, purpose limitation, data minimisation, and documented retention. Personally identifying data must not be sent to unapproved services.'),
            sec('Human oversight', 'Human escalation is mandatory for sensitive student advice. Academic staff remain accountable for assessment decisions.'),
            sec('Risk register', 'Risk R-04: incorrect student advice from generative AI. Mitigations: approved knowledge sources, confidence thresholds, human escalation, monthly quality review.', tables=[(['Risk', 'Severity', 'Owner'], [['R-04 Incorrect student advice', 'High', 'Student Services'], ['R-07 Personal data exposure', 'High', 'Information Security'], ['R-09 Accessibility gaps', 'Medium', 'Digital Experience']])]),
        ]),
        ('05_scuf_student_experience_survey_2026.pdf', 'Student Experience Survey 2026', 'Southern Crossbridge University (SCU-F)', '20 December 2026', [
            sec('Methodology', 'Synthetic survey of 1,200 SCU-F students conducted in November 2026. Results are illustrative and are not a real student survey.'),
            sec('Key findings', 'Students prioritised faster enrolment advice, clear timetable information, and access to a human adviser for sensitive cases.', tables=[(['Measure', 'Result'], [['Overall satisfaction', '3.9/5'], ['Want faster enrolment answers', '68%'], ['Prefer human help for complex cases', '76%'], ['Comfortable with AI for routine FAQs', '62%']])]),
            sec('Implications', 'Survey findings support a limited opt-in student assistant pilot, with accessibility checks and human escalation.'),
        ]),
        ('06_northbridge_ai_strategy_2026_2029.pdf', 'AI Strategy 2026-2029', 'Northbridge University (NBU) - Fictional', '10 August 2026', [
            sec('Strategic priorities', 'NBU prioritises research computing, staff productivity, digital student services, and responsible AI governance. This institution is fictional.'),
            sec('Investment plan', 'NBU proposes AUD 12.0 million over four years, subject to annual budget approval. This is a proposed, not fully approved, investment.', tables=[(['Priority', '2026', '2027', '2028', '2029'], [['Research computing', '0.8', '1.4', '1.4', '1.0'], ['Student services', '0.4', '0.8', '1.0', '0.8'], ['Staff capability', '0.3', '0.5', '0.6', '0.5'], ['Governance', '0.5', '0.5', '0.5', '0.5'], ['Total (AUD m)', '2.0', '3.2', '3.5', '3.3']])]),
            sec('Roadmap', '2027: AI research assistant proof of concept. 2028: student-support pilot. 2029: evaluation and scale decision.'),
        ]),
        ('07_northbridge_annual_report_2025.pdf', 'Annual Report 2025', 'Northbridge University (NBU) - Fictional', '28 April 2026', [
            sec('Institutional overview', 'NBU enrolled 24,600 students in 2025 and employed 2,050 staff. These are fictional figures.'),
            sec('Student outcomes', 'First-year retention was 85 percent and student satisfaction was 4.0 out of 5.', tables=[(['Measure', '2025'], [['Students enrolled', '24,600'], ['First-year retention', '85%'], ['Student satisfaction', '4.0/5']])]),
            sec('Financial summary', 'Operating revenue was AUD 428 million in 2025. No 2026-2029 AI strategy expenditure is recognised as an approved 2025 commitment.', tables=[(['Item', '2025 (AUD m)'], [['Operating revenue', '428'], ['Operating expenses', '416'], ['Operating surplus', '12']])]),
        ]),
        ('08_bayside_digital_transformation_strategy.pdf', 'Digital Transformation Strategy 2026-2028', 'Bayside Institute of Technology (BIT) - Fictional', '5 June 2026', [
            sec('Transformation priorities', 'BIT focuses on digital admissions, learning analytics, cloud infrastructure, and staff digital capability. It is a fictional tertiary provider.'),
            sec('Digital investment', 'BIT plans AUD 5.6 million in digital transformation funding across 2026-2028, of which AUD 1.2 million is earmarked for AI-related experimentation.', tables=[(['Program', '2026-2028 (AUD m)'], [['Digital admissions', '1.5'], ['Learning analytics', '1.1'], ['Cloud modernisation', '1.8'], ['AI experimentation', '1.2'], ['Total', '5.6']])]),
            sec('Milestones', '2026: data platform upgrade. 2027: analytics dashboards. 2028: evaluation of AI advising pilots.'),
        ]),
        ('09_higher_education_ai_market_outlook_2026.pdf', 'Australian Higher Education AI Market Outlook 2026', 'Fictional Sector Intelligence Observatory', '15 November 2026', [
            sec('Scope and limitations', 'This is a synthetic market intelligence briefing, not an authentic Australian sector survey. All institutions and numeric observations are invented.'),
            sec('Sector themes', 'Common priorities include student service automation, responsible AI governance, teaching support, research computing, and workforce upskilling.'),
            sec('Comparative investment', 'The figures below have different approval statuses and periods and must not be compared as equivalent committed expenditure.', tables=[(['Institution', 'AI/digital amount', 'Period', 'Status'], [['SCU-F', 'AUD 8.4m AI', '2026-2028', 'Approved'], ['NBU', 'AUD 12.0m AI', '2026-2029', 'Proposed'], ['BIT', 'AUD 1.2m AI subset', '2026-2028', 'Planned']])]),
            sec('Research gaps', 'Published strategies do not establish realised returns. Compare actual expenditure, outcome definitions, reporting periods, and approval status before drawing conclusions.'),
        ]),
        ('10_scuf_partnership_announcement_2027.pdf', 'SCU-F AI Partnership Announcement - Unverified Claims', 'Southern Crossbridge University (SCU-F) - Fictional', '12 October 2027', [
            sec('Announcement', 'An unverified fictional media release claims that SCU-F has committed AUD 10.0 million to AI transformation and has fully deployed the Compass Student Assistant to all students.'),
            sec('Claim register', 'These claims are deliberately inconsistent with the approved 2026-2028 strategy (AUD 8.4 million) and September 2027 progress report (limited pilot). They are intended to test InsightForge conflict detection.', tables=[(['Claim', 'Release assertion', 'Baseline evidence'], [['AI budget', 'AUD 10.0m committed', 'AUD 8.4m approved'], ['Compass status', 'Fully deployed', 'Pilot of 2,500 students']])]),
            sec('Partnership status', 'The release further claims a signed production contract with EduPilot Systems. The baseline strategy describes only a planned non-binding memorandum of understanding. No verified contract evidence is provided.'),
            sec('Reliability notice', 'This PDF is a deliberate low-credibility synthetic source. Do not treat its assertions as established facts.'),
        ]),
    ]
    for filename, title, institution, date, sections in specs:
        target = OUTPUT / filename
        create_pdf(target, title, institution, date, sections)
        print(f'CREATED: {target}')
    files = sorted(OUTPUT.glob('*.pdf'))
    print(f'\nPDF files in {OUTPUT}: {len(files)}')
    if len(files) != 10:
        print('NOTE: directory contains extra PDFs. Use a clean output folder for exactly 10.')


if __name__ == '__main__':
    build_dataset()
