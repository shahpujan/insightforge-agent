'use client';
import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { UploadCloud, FileText, X, Globe, Database, Clock3, Sparkles, Check, History } from 'lucide-react';
import { useData } from '@/components/history';
import { PageHeading, Panel, Badge } from '@/components/ui';
import { researchQuestion } from '@/lib/mock-data';
import { estimateResearch } from '@/lib/research-eta';
import { researchService, uploadErrors } from '@/lib/services';
import type { Uploaded } from '@/lib/types';

const starters = [
    researchQuestion,
    'What competitive advantages are emerging from university investment in AI-enabled student support?',
    'Compare retention outcomes for domestic and international students over the last five years.',
    'How are battery storage costs changing the economics of solar farms in Australia?',
    'Which pricing strategies are helping payroll software providers win small businesses in Southeast Asia?',
];
const options = [
    { id: 'web_search', label: 'Web Search', text: 'Public research and news across industries', icon: Globe },
    { id: 'uploaded_pdf', label: 'Uploaded Documents', text: 'PDF reports and documents on any topic', icon: FileText },
    { id: 'prior_report', label: 'Prior Reports', text: 'Select previous InsightForge reports', icon: History },
    { id: 'database', label: 'University Database', text: 'Specialised student and enrolment data', icon: Database },
] as const;
type Source = typeof options[number]['label'];
type Attachment = { file: File; result?: Uploaded; failed?: boolean };

function ReportPicker({ selected, onChange }: { selected: string[]; onChange: (ids: string[]) => void }) {
    const { data, error } = useData(researchService.history);
    if (error) return <p className="error-message" role="alert">Could not load reports. {error}</p>;
    if (!data) return <p className="empty-caption" role="status">Loading reports…</p>;
    if (!data.length) return <p className="empty-caption">No completed reports yet.</p>;
    return <ul className="file-list" aria-label="Choose prior reports">
        {data.map(({ run_id, research_brief }) => <li key={run_id}>
            <div><label><input type="checkbox" checked={selected.includes(run_id)}
                onChange={e => onChange(e.target.checked ? [...selected, run_id] : selected.filter(id => id !== run_id))}/>
                <strong> {research_brief}</strong></label></div>
        </li>)}
    </ul>;
}
export default function BriefPage() {
    const router = useRouter();
    const [question, setQuestion] = useState('');
    const [files, setFiles] = useState<Attachment[]>([]);
    const [sources, setSources] = useState<Source[]>([]);
    const [reportIds, setReportIds] = useState<string[]>([]);
    const useDocuments = sources.includes('Uploaded Documents');
    const useReports = sources.includes('Prior Reports');
    const selectedSources = options.filter(o => sources.includes(o.label)).map(o => o.id);
    const estimate = estimateResearch(question, selectedSources, files.length, reportIds.length);
    const pending = files.filter(f => f.result?.status !== 'indexed');
    const [error, setError] = useState('');
    const [busy, setBusy] = useState('');
    const [dragging, setDragging] = useState(false);
    function addFiles(incoming: FileList) {
        if (busy) return;
        const accepted = Array.from(incoming).filter(f =>
            !files.some(({file}) => file.name === f.name && file.size === f.size));
        if (accepted.some(f => !f.name.toLowerCase().endsWith('.pdf') || f.size > 20 * 1024 * 1024)) {
            return setError('Choose PDF files up to 20 MB each. No files from this selection were added.');
        }
        if (files.length + accepted.length > 10) return setError('You can attach up to 10 PDF files.');
        setFiles([...files, ...accepted.map(file => ({ file }))]);
        setError('');
    }

    async function upload() {
        if (!pending.length) return files;
        setBusy('Indexing PDFs…');
        setError('');
        try {
            const { documents } = await researchService.upload(pending.map(f => f.file));
            if (documents.length !== pending.length || documents.some(d => d.status === 'indexed' && !d.document_id)) {
                throw new Error('Incomplete upload response. Check the files before retrying.');
            }
            // FastAPI returns one result per file in multipart order, including failures.
            let index = 0;
            // Return the new IDs immediately instead of waiting for React's next render.
            const indexed = files.map(f => f.result?.status === 'indexed' ? f : { file: f.file, result: documents[index++] });
            setFiles(indexed);
            const errors = uploadErrors(documents);
            if (errors) setError('Research has not started. Remove or replace failed files. ' + errors);
            return errors ? null : indexed;
        } catch (err) {
            setFiles(files.map(f => f.result?.status === 'indexed' ? f : { file: f.file, failed: true }));
            setError(err instanceof Error ? err.message : 'PDF upload failed.');
            return null;
        } finally {
            setBusy('');
        }
    }
    async function run() {
        if (busy) return;
        if (!question.trim()) return setError('Enter a research question.');
        if (!sources.length) return setError('Select at least one research source.');
        if (useDocuments && !files.length) return setError('Add at least one PDF.');
        if (useReports && !reportIds.length) return setError('Select at least one prior report.');
        setError('');
        try {
            const indexed = useDocuments ? await upload() : [];
            if (!indexed) return;
            setBusy('Starting research…');
            const { run_id } = await researchService.start(question.trim(), {
                selected_sources: selectedSources,
                document_ids: indexed.map(f => f.result!.document_id),
                prior_report_ids: useReports ? reportIds : [],
            });
            router.push('/progress?run_id=' + encodeURIComponent(run_id));
        } catch (err) {
            setError(err instanceof Error ? err.message : 'Unable to start research.');
        } finally {
            // Next.js can preserve this page when navigating back from a report.
            setBusy('');
        }
    }
    return <>
    <PageHeading eyebrow="START WITH A GOOD QUESTION" title="What would you like to understand?" description="Give your research team a brief. We’ll bring the perspectives together."/>
    <div className="brief-layout">
    <div>
    <Panel title="Research brief" subtitle="Be specific about your topic, scope and the decision you need to make.">
    <label className="field-label" htmlFor="brief">Your research question</label>
    <textarea disabled={!!busy} id="brief" maxLength={500} rows={5} placeholder="For example, how has AI adoption affected customer support costs in retail over the past three years?" value={question} onChange={e => setQuestion(e.target.value)} aria-describedby="brief-counter brief-error"/>
    <div className="field-help">
    <span>Include a timeframe, industry or organisation for a more focused brief.</span>
    <span id="brief-counter" aria-live="polite">
    {question.length}/500</span>
    </div>
    <div className="starters-label">
    <Sparkles size={15}/>Need a starting point?</div>
    <div className="starters">
        {starters.map(s => <button disabled={!!busy} key={s} onClick={() => setQuestion(s)}>
        {s}
        </button>)}
    </div>
    </Panel>
    <Panel title="Your documents" subtitle="Give your agents more context with relevant reports and research." action={<Badge>Optional</Badge>}>
    <label className={`dropzone ${dragging ? 'dragging' : ''}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={e => { e.preventDefault(); setDragging(false); addFiles(e.dataTransfer.files); }}>
    <UploadCloud size={29}/>
    <strong>Drop your PDFs here, or <span>browse files</span>
    </strong>
    <small>PDF only · Up to 20 MB each · Maximum 10 files</small>
    <input type="file" disabled={!!busy} accept=".pdf,application/pdf" multiple aria-label="Upload research PDFs" onChange={e => { if (e.target.files)
            addFiles(e.target.files); e.target.value = ''; }}/>
    </label>
        {files.length === 0 ? <p className="empty-caption">No documents attached. PDFs are optional.</p> : <ul className="file-list">
            {files.map(({file: f, result, failed}, i) => <li key={`${f.name}-${i}`}>
            <FileText size={18}/>
            <div>
            <strong>
            {f.name}
            </strong>
            <small>
            {(f.size / 1024 / 1024).toFixed(2)} MB · {result?.status === 'indexed' ? 'Indexed'
                : busy === 'Indexing PDFs…' ? busy : failed ? 'Upload unsuccessful'
                : result?.error || result?.status || 'Ready to upload'}</small>
            </div>
            <button disabled={!!busy} aria-label={`Remove ${f.name}`} className="icon-button" onClick={() => setFiles(files.filter((_, n) => n !== i))}>
            <X size={17}/>
            </button>
            </li>)}
        </ul>}
        {files.length > 0 && <p className="micro-copy">Only attached PDFs are eligible for this run. Removing an attachment does not delete it from the index.</p>}
        {pending.length > 0 && <button className="text-link" disabled={!!busy} onClick={upload}>Upload PDFs</button>}
    </Panel>
    </div>
    <aside>
    <Panel title="Build your research team" subtitle="Select one or more sources for this research.">
    <div className="source-options">
        {options.map(({ label, text, icon: Icon }) => <label className="source-option" key={label}>
        <span className="source-option-icon">
        <Icon size={20}/>
        </span>
        <span>
        <strong>
        {label}
        </strong>
        <small>
        {text}
        </small>
        </span>
        <input type="checkbox" role="switch" disabled={!!busy} checked={sources.includes(label)}
            onChange={e => {
                setSources(e.target.checked ? [...sources, label] : sources.filter(s => s !== label));
                if (label === 'Prior Reports' && !e.target.checked) setReportIds([]);
            }}/>
        </label>)}
    </div>
    {sources.includes('Prior Reports') && <ReportPicker selected={reportIds} onChange={setReportIds}/>}
    {estimate && <div className="runtime" role="status">
    <Clock3 size={18}/>
    <div>
    <strong>Estimated research time: {estimate.minMinutes}–{estimate.maxMinutes} minutes</strong>
    <small>Based on approximately {estimate.tasks} research tasks. Actual time may vary.</small>
    </div>
    </div>}
    <div id="brief-error" role="alert">
        {error && <p className="error-message">
        {error}
        </p>}
    </div>
    <button className="button primary full" disabled={!!busy} onClick={run}>
    <Sparkles size={17}/>
    {busy || 'Run research'}
    </button>
    <p className="micro-copy">Enable Uploaded Documents to use the PDFs attached to this brief.</p>
    </Panel>
    <div className="quiet-note">
    <Check size={18}/>
    <p>Your brief is sent to FastAPI. Planner memory is not connected.</p>
    </div>
    </aside>
    </div>
    </>;
}


